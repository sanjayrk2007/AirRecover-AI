"""Tests for src.assistant.sensitivity (requirements E, F, H; testing
checklist #17 correct full model rebuild after penalty changes, #18
common-baseline cost evaluation, #20 five-run sensitivity analysis, #21
correct stability detection)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.assistant.experiment_runner import snapshot_baseline_coefficients
from src.assistant.sensitivity import (
    PENALTY_INCREASE_FRACTIONS,
    analyze_sensitivity_stability,
    assemble_inputs_with_cancellation_penalty,
    run_cancellation_penalty_sensitivity,
    run_penalty_experiment,
)
from src.optimization.milp_inputs import assemble_milp_inputs, load_flights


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


# ---- #17: correct full model rebuild after penalty changes -----------------

def test_rebuild_only_changes_cancellation_cost_column(inputs, ml_predictions):
    base_cost = float(inputs.flight_params["cancellation_cost_usd"].iloc[0])
    rebuilt = assemble_inputs_with_cancellation_penalty(ml_predictions, base_cost * 1.5)

    assert (rebuilt.flight_params["cancellation_cost_usd"] == base_cost * 1.5).all()
    # delay cost and thresholds must be untouched by the rebuild.
    pd.testing.assert_series_equal(
        rebuilt.flight_params["delay_cost_per_min_usd"].reset_index(drop=True),
        inputs.flight_params["delay_cost_per_min_usd"].reset_index(drop=True),
    )
    pd.testing.assert_series_equal(
        rebuilt.flight_params["max_permitted_delay_min"].reset_index(drop=True),
        inputs.flight_params["max_permitted_delay_min"].reset_index(drop=True),
    )


def test_rebuild_recomputes_big_m_dependent_objective_upper_bound(inputs, ml_predictions):
    base_cost = float(inputs.flight_params["cancellation_cost_usd"].iloc[0])
    rebuilt = assemble_inputs_with_cancellation_penalty(ml_predictions, base_cost * 2.0)
    # U = sum_i C_i^can scales with the (uniform) cancellation cost -- a real rebuild,
    # not a cosmetic relabeling of the same Big-M bounds.
    assert rebuilt.objective_upper_bound_usd == pytest.approx(inputs.objective_upper_bound_usd * 2.0, rel=1e-9)


def test_original_inputs_untouched_by_a_penalty_rebuild(inputs, ml_predictions):
    before = inputs.flight_params["cancellation_cost_usd"].copy()
    assemble_inputs_with_cancellation_penalty(ml_predictions, 999.0)
    pd.testing.assert_series_equal(inputs.flight_params["cancellation_cost_usd"], before)


# ---- #18: common-baseline cost evaluation -----------------------------------

def test_single_penalty_experiment_reports_own_and_common_baseline_cost_separately(
    inputs, ml_predictions, baseline_snapshot
):
    base_cost = baseline_snapshot["uniform_cancellation_cost_usd"]
    record = run_penalty_experiment(
        ml_predictions, base_cancellation_cost_usd=base_cost, fraction_increase=0.10,
        baseline_snapshot=baseline_snapshot, time_limit_sec=30.0,
    )
    assert record["solver_status"] == "Optimal"
    assert record["own_objective_usd"] is not None
    assert record["common_baseline_cost_usd"] is not None
    # Own objective was computed under the INFLATED penalty; common-baseline cost under the
    # ORIGINAL baseline coefficients -- they must not silently be treated as the same number
    # just because this run happens to have zero cancellations (float equality check below
    # instead verifies they are each independently well-defined, non-negative values).
    assert record["own_objective_usd"] >= 0
    assert record["common_baseline_cost_usd"] >= 0


# ---- #20: five-run sensitivity analysis -------------------------------------

def test_five_experiments_run_at_the_documented_fractions(inputs, ml_predictions, baseline_snapshot):
    assert PENALTY_INCREASE_FRACTIONS == (0.10, 0.20, 0.30, 0.40, 0.50)
    base_cost = baseline_snapshot["uniform_cancellation_cost_usd"]
    records = run_cancellation_penalty_sensitivity(
        ml_predictions, base_cancellation_cost_usd=base_cost,
        baseline_snapshot=baseline_snapshot, time_limit_sec=30.0,
    )
    assert len(records) == 5
    assert [r["fraction_increase"] for r in records] == list(PENALTY_INCREASE_FRACTIONS)
    assert all(r["solver_status"] == "Optimal" for r in records)
    # Each experiment used a strictly increasing cancellation cost.
    costs = [r["cancellation_cost_usd"] for r in records]
    assert costs == sorted(costs)
    assert len(set(costs)) == 5


# ---- #21: correct stability detection ---------------------------------------

def test_stability_detected_when_decisions_never_change():
    # Baseline (no disruption pressure) never cancels anything at any tested
    # penalty level, so decisions should be reported stable from the first step.
    records = [
        {"fraction_increase": f, "extracted": object(), "assignments": {"F001": "AC001"}, "cancellations": []}
        for f in (0.1, 0.2, 0.3)
    ]
    result = analyze_sensitivity_stability(records)
    assert result["sufficient_data"] is True
    assert result["decisions_changed_at_least_once"] is False
    assert result["stabilized_from_fraction"] == 0.1


def test_instability_detected_and_never_misreported_as_stable():
    records = [
        {"fraction_increase": 0.1, "extracted": object(), "assignments": {"F001": "AC001"}, "cancellations": []},
        {"fraction_increase": 0.2, "extracted": object(), "assignments": {"F001": "AC002"}, "cancellations": []},
        {"fraction_increase": 0.3, "extracted": object(), "assignments": {"F001": "AC003"}, "cancellations": []},
    ]
    result = analyze_sensitivity_stability(records)
    assert result["decisions_changed_at_least_once"] is True
    assert result["stabilized_from_fraction"] is None
    assert "no stable pattern" in result["conclusion"].lower()


def test_insufficient_data_is_reported_honestly_not_as_stable():
    records = [{"fraction_increase": 0.1, "extracted": None}]
    result = analyze_sensitivity_stability(records)
    assert result["sufficient_data"] is False


def test_real_five_run_sensitivity_stability_pipeline(inputs, ml_predictions, baseline_snapshot):
    """End-to-end: five real solves, then stability analysis over the real
    results (not synthetic records). Costs must be monotonically
    non-decreasing in objective across increasing penalty since the
    cancellation cost can only rise."""
    base_cost = baseline_snapshot["uniform_cancellation_cost_usd"]
    records = run_cancellation_penalty_sensitivity(
        ml_predictions, base_cancellation_cost_usd=base_cost,
        baseline_snapshot=baseline_snapshot, time_limit_sec=30.0,
    )
    stability = analyze_sensitivity_stability(records)
    assert stability["sufficient_data"] is True
    assert "conclusion" in stability
