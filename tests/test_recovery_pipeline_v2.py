"""Tests for the deterministic-vs-ML comparison, sensitivity analysis, and
the structured ML-to-recovery demo report. Uses the real synthetic Level 4
network (data/synthetic/operations/, which IS checked in) and the checked-in
synthetic feature fixture (tests/fixtures/sample_or_demo_flights.csv), so
these run unmodified on a fresh clone.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.optimization.compare_deterministic_vs_ml_plans import (
    DEFAULT_FIXTURE_PATH,
    _load_ml_predictions,
    run_comparison,
)
from src.optimization.optimize_recovery import INPUT_DIR
from src.optimization.run_ml_to_recovery_demo import build_report
from src.optimization.sensitivity_analysis import (
    shifted_band_mass,
    sweep_band_mass_shift,
    sweep_budget_and_lambda,
    sweep_cancellation_params,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def network():
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)
    return flights, aircraft


@pytest.fixture(scope="module")
def ml_predictions(network):
    flights, _ = network
    return _load_ml_predictions(flights, DEFAULT_FIXTURE_PATH)


# ============================================================
# Fresh-clone reproducibility: this is the exact script that previously
# raised FileNotFoundError on a clean checkout (see repository review).
# ============================================================

def test_demo_report_runs_on_fresh_clone_fixture(network):
    flights, aircraft = network
    report = build_report(flights, aircraft, DEFAULT_FIXTURE_PATH)
    assert set(report.keys()) == {
        "data_provenance", "ml_predictions", "scenario_assumptions",
        "optimization_decisions", "measured_outcomes",
    }
    assert "NOT real BTS/AA data" in report["data_provenance"]


def test_demo_report_ml_predictions_cover_every_flight(network):
    flights, aircraft = network
    report = build_report(flights, aircraft, DEFAULT_FIXTURE_PATH)
    predicted_ids = {p["flight_id"] for p in report["ml_predictions"]["predictions"]}
    assert predicted_ids == set(flights["flight_id"])


def test_demo_report_scenario_weights_sum_to_one(network):
    flights, aircraft = network
    report = build_report(flights, aircraft, DEFAULT_FIXTURE_PATH)
    assert report["scenario_assumptions"]["weights_sum_to_one"] is True


def test_demo_report_distinguishes_prediction_from_simulation(network):
    """Regression guard for report-clarity requirement: a prediction
    section must never silently claim to be a measured outcome."""
    flights, aircraft = network
    report = build_report(flights, aircraft, DEFAULT_FIXTURE_PATH)
    assert "predict" not in report["measured_outcomes"]["note"].lower().replace("predictor", "")
    assure_keys = {"no_intervention", "deterministic_plan_under_full_scenario_set",
                   "ml_informed_plan_under_full_scenario_set"}
    assert assure_keys.issubset(report["measured_outcomes"].keys())


def test_demo_report_rejects_undersized_fixture(tmp_path, network):
    flights, aircraft = network
    small_fixture = tmp_path / "too_small.csv"
    pd.read_csv(DEFAULT_FIXTURE_PATH).iloc[:2].to_csv(small_fixture, index=False)
    with pytest.raises(ValueError, match="has 2 rows but the synthetic"):
        build_report(flights, aircraft, small_fixture)


# ============================================================
# Deterministic vs ML comparison
# ============================================================

def test_comparison_includes_both_plan_types(network, ml_predictions):
    flights, aircraft = network
    result = run_comparison(flights, aircraft, ml_predictions, budget_grid=(None,))
    plan_names = set(result["plan_name"])
    assert {"deterministic_nominal_only", "ml_informed"}.issubset(plan_names)


def test_comparison_respects_budget_constraint(network, ml_predictions):
    flights, aircraft = network
    result = run_comparison(flights, aircraft, ml_predictions, budget_grid=(3000,))
    feasible = result[result["infeasible_reason"].isna()]
    assert (feasible["cost_inr"] <= 3000).all()


def test_comparison_flags_infeasible_plans_explicitly(network, ml_predictions):
    flights, aircraft = network
    result = run_comparison(flights, aircraft, ml_predictions, budget_grid=(1000,))
    # manual_plan costs 9000 INR, so under a 1000 budget it must be
    # explicitly flagged infeasible, never silently dropped or silently
    # reported as feasible.
    manual_row = result[(result["budget_inr"] == 1000) & (result["plan_name"] == "manual_plan")].iloc[0]
    assert manual_row["infeasible_reason"] is not None
    assert pd.isna(manual_row["objective_value"])


# ============================================================
# Sensitivity analysis
# ============================================================

def test_shifted_band_mass_sums_to_one_across_range():
    for shift in (-0.1, -0.05, 0.0, 0.05, 0.1, 0.5):
        masses = shifted_band_mass(shift)
        assert sum(masses.values()) == pytest.approx(1.0, abs=1e-9)
        assert all(v >= 0 for v in masses.values())


def test_budget_lambda_sweep_shape(network, ml_predictions):
    flights, aircraft = network
    df = sweep_budget_and_lambda(
        flights, aircraft, ml_predictions,
        budget_grid=(None, 5000), lambda_grid=(0.001, 0.01),
    )
    assert len(df) == 4
    assert set(df.columns) >= {"lambda_cost", "budget_inr", "expected_delay_min", "cost_inr", "objective_value"}


def test_budget_sweep_tighter_budget_never_increases_cost(network, ml_predictions):
    flights, aircraft = network
    df = sweep_budget_and_lambda(
        flights, aircraft, ml_predictions,
        budget_grid=(None, 10_000, 3_000), lambda_grid=(0.002,),
    )
    df = df.set_index("budget_inr")
    unconstrained_cost = df.loc["unconstrained", "cost_inr"]
    tight_cost = df.loc[3000, "cost_inr"]
    assert tight_cost <= unconstrained_cost


def test_cancellation_sweep_threshold_monotonically_reduces_affected_flights(network, ml_predictions):
    flights, aircraft = network
    df = sweep_cancellation_params(
        flights, aircraft, ml_predictions,
        threshold_grid=(0.02, 0.10, 0.30), disruption_min_grid=(180,),
    )
    df = df.sort_values("cancellation_threshold")
    affected = df["flights_realizing_cancellation"].tolist()
    assert affected == sorted(affected, reverse=True)


def test_band_mass_shift_sweep_increases_expected_delay_with_more_tail_mass(network, ml_predictions):
    flights, aircraft = network
    df = sweep_band_mass_shift(flights, aircraft, ml_predictions, shift_grid=(-0.05, 0.0, 0.1))
    df = df.sort_values("tail_mass_shift")
    # Shifting mass from the (smaller) p50 band to the (larger) tail band
    # should never decrease expected delay.
    delays = df["expected_delay_min"].tolist()
    assert delays == sorted(delays)


def test_band_mass_shift_restores_original_module_state_after_sweep(network, ml_predictions):
    """sweep_band_mass_shift temporarily monkeypatches module-level
    DELAY_BAND_MASS; it must restore it even if called repeatedly."""
    import src.optimization.scenario_framework as sf
    original = dict(sf.DELAY_BAND_MASS)
    flights, aircraft = network
    sweep_band_mass_shift(flights, aircraft, ml_predictions, shift_grid=(0.05,))
    assert sf.DELAY_BAND_MASS == original
