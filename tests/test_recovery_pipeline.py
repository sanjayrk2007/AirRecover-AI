"""Integration tests for the end-to-end ML -> scenario -> MILP v1.0 recovery
pipeline (src/optimization/recovery_pipeline.py).

These tests exercise the ORCHESTRATION layer only. The underlying ML model,
scenario framework, and MILP formulation each have their own dedicated test
suites (test_milp_*.py, test_scenario_framework.py, etc.) and are not
re-verified here. What IS verified here:

  - the happy path produces a validated, correctly-labeled result end to end
  - every documented failure mode is handled safely and labeled honestly
    (never presenting an unvalidated/unavailable solution as optimal)
  - the structured output keeps ML predictions, scenario assumptions,
    solver diagnostics, independent validation and recovery decisions in
    clearly separate sections, with no generated LLM narrative mixed in

Note: assemble_milp_inputs() (reused unchanged) always loads the approved
Milestone 1 synthetic flights/aircraft network itself, so this pipeline
takes no flights/aircraft override parameters -- only ML predictions /
features, which is where disruption information actually enters the
system. Tests therefore load the same network directly for assertions.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.ml.inference import DisruptionPredictor
from src.optimization import recovery_pipeline as rp
from src.optimization.milp_inputs import load_flights

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests/fixtures/sample_or_demo_flights.csv"


@pytest.fixture(scope="module")
def flights():
    return load_flights()


@pytest.fixture(scope="module")
def flight_features():
    return pd.read_csv(FIXTURE_PATH)


@pytest.fixture(scope="module")
def predictor():
    return DisruptionPredictor()


@pytest.fixture(scope="module")
def flat_ml_predictions(flights):
    """Illustrative uniform predictions, same convention used by
    milp_model.run_milp_demo -- used where tests only need valid
    predictions and are not exercising the ML layer itself."""
    return pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })


# ============================================================
# Happy path
# ============================================================

def test_happy_path_scores_features_and_returns_optimal(flights, flight_features, predictor):
    result = rp.run_recovery_pipeline(flight_features=flight_features, predictor=predictor)
    assert result["status"] == "optimal"
    assert result["failed_stage"] is None
    assert result["recovery_decisions"] is not None
    assert result["ml_predictions"]["flights_scored"] == len(flights)
    assert result["scenario_assumptions"]["weights_sum_to_one"] is True
    assert result["solver_diagnostics"]["solver_status"] == "Optimal"


def test_happy_path_accepts_precomputed_predictions(flights, flat_ml_predictions):
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] == "optimal"
    decisions = result["recovery_decisions"]
    assert decisions["operated_flights"] + decisions["cancelled_flights"] == len(flights)


def test_independent_validation_matches_solver_objective(flat_ml_predictions):
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    iv = result["independent_validation"]
    assert iv["performed"] is True
    assert iv["matches_within_tolerance"] is True
    assert iv["absolute_difference_usd"] < 0.01


def test_recovery_decisions_structure_is_well_formed(flights, flat_ml_predictions):
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    decisions = result["recovery_decisions"]
    assert set(decisions) == {
        "aircraft_assignments", "cancellations", "reassignments",
        "delays_by_flight_by_scenario", "cost_breakdown_usd",
        "operated_flights", "cancelled_flights", "reassigned_flights",
    }
    assert len(decisions["aircraft_assignments"]) == len(flights)
    assert set(decisions["delays_by_flight_by_scenario"]) == set(flights["flight_id"])
    for key in ("cancellation_cost", "expected_delay_cost", "expected_excess_penalty", "total_objective"):
        assert key in decisions["cost_breakdown_usd"]


def test_llm_explanation_is_reserved_and_never_generated(flat_ml_predictions):
    """STRICT RULE: LLM explanations stay separate from optimization decisions."""
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["llm_explanation"] is None


def test_result_status_is_always_from_known_vocabulary(flat_ml_predictions):
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] in rp.ALL_STATUSES


# ============================================================
# Invalid input handling
# ============================================================

def test_rejects_both_flight_features_and_ml_predictions(flight_features, flat_ml_predictions):
    result = rp.run_recovery_pipeline(flight_features=flight_features, ml_predictions=flat_ml_predictions)
    assert result["status"] == "input_error"
    assert "exactly one" in result["message"].lower()


def test_rejects_neither_flight_features_nor_ml_predictions():
    result = rp.run_recovery_pipeline()
    assert result["status"] == "input_error"


def test_input_error_on_missing_prediction_columns(flat_ml_predictions):
    bad_predictions = flat_ml_predictions.drop(columns=["cancellation_probability"])
    result = rp.run_recovery_pipeline(ml_predictions=bad_predictions)
    assert result["status"] == "input_error"
    assert "cancellation_probability" in result["message"]
    assert result["recovery_decisions"] is None


def test_input_error_on_prediction_coverage_mismatch(flat_ml_predictions):
    """Missing predictions for one flight must be rejected explicitly, never
    silently treated as low-risk (see scenario_framework.validate_ml_predictions)."""
    partial_predictions = flat_ml_predictions.iloc[:-1]
    result = rp.run_recovery_pipeline(ml_predictions=partial_predictions)
    assert result["status"] == "input_error"
    assert result["recovery_decisions"] is None


def test_input_error_on_out_of_range_probability(flat_ml_predictions):
    bad_predictions = flat_ml_predictions.copy()
    bad_predictions.loc[0, "delay_probability"] = 1.5
    result = rp.run_recovery_pipeline(ml_predictions=bad_predictions)
    assert result["status"] == "input_error"
    assert result["recovery_decisions"] is None


def test_input_error_when_flight_features_missing_flight_id(flight_features, predictor):
    bad_features = flight_features.drop(columns=["flight_id"])
    result = rp.run_recovery_pipeline(flight_features=bad_features, predictor=predictor)
    assert result["status"] == "input_error"
    assert "flight_id" in result["message"]


def test_input_error_when_flight_features_missing_required_ml_feature(flight_features, predictor):
    bad_features = flight_features.drop(columns=["distance"])
    result = rp.run_recovery_pipeline(flight_features=bad_features, predictor=predictor)
    assert result["status"] == "input_error"
    assert "missing required input features" in result["message"].lower()


def test_input_error_on_empty_flight_features(predictor):
    result = rp.run_recovery_pipeline(flight_features=pd.DataFrame(), predictor=predictor)
    assert result["status"] == "input_error"


def test_error_results_never_claim_success(flat_ml_predictions):
    bad_predictions = flat_ml_predictions.drop(columns=["cancellation_probability"])
    result = rp.run_recovery_pipeline(ml_predictions=bad_predictions)
    assert result["status"] not in rp.SUCCESS_STATUSES
    assert result["recovery_decisions"] is None
    assert result["independent_validation"] is None


# ============================================================
# Solver / validation failure handling
# ============================================================

def test_solver_unavailable_is_reported_safely(monkeypatch, flat_ml_predictions):
    def _raise_unavailable(*args, **kwargs):
        raise RuntimeError("CBC solver (COIN_CMD) is not available in this environment.")

    monkeypatch.setattr(rp, "solve_milp_model", _raise_unavailable)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] == "solver_unavailable"
    assert result["recovery_decisions"] is None


def test_solver_error_is_reported_safely(monkeypatch, flat_ml_predictions):
    def _raise_generic(*args, **kwargs):
        raise OSError("solver process crashed")

    monkeypatch.setattr(rp, "solve_milp_model", _raise_generic)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] == "solver_error"
    assert result["recovery_decisions"] is None


def test_infeasible_solver_status_never_reported_as_a_usable_plan(monkeypatch, flat_ml_predictions):
    """Simulates CBC proving infeasibility (this network's cancellation
    escape valve makes genuine infeasibility hard to construct from real
    data, so the solver outcome is faked here to test the pipeline's own
    handling of that status in isolation)."""
    def _fake_infeasible(model, time_limit_sec=None, msg=False):
        return {"status": "Infeasible", "has_solution": False, "objective_usd": None, "solve_time_sec": 0.01}

    monkeypatch.setattr(rp, "solve_milp_model", _fake_infeasible)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] == "infeasible"
    assert result["recovery_decisions"] is None
    assert result["status"] != "optimal"


def test_feasible_not_proven_optimal_is_never_relabeled_optimal(monkeypatch, flat_ml_predictions):
    """Runs the REAL solver, then relabels its status metadata from Optimal
    to Feasible to simulate a time-limited run that stops at a valid
    incumbent without proving optimality. The underlying variable values
    are untouched, so constraint + objective validation still run for
    real against a genuine incumbent."""
    real_solve = rp.solve_milp_model

    def _relabel_as_feasible(model, time_limit_sec=None, msg=False):
        result = real_solve(model, time_limit_sec=time_limit_sec, msg=msg)
        assert result["status"] == "Optimal"  # sanity: this network solves to proven optimality
        result["status"] = "Feasible"
        return result

    monkeypatch.setattr(rp, "solve_milp_model", _relabel_as_feasible)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] == "feasible_not_proven_optimal"
    assert "not proven optimal" in result["message"].lower()
    assert result["recovery_decisions"] is not None


def test_validation_failure_downgrades_status_and_withholds_decisions(monkeypatch, flat_ml_predictions):
    def _fake_mismatch(extracted, inputs, config):
        return {
            "performed": True,
            "solver_objective_usd": 100.0,
            "independent_objective_usd": 999.0,
            "absolute_difference_usd": 899.0,
            "tolerance_usd": 1.0,
            "matches_within_tolerance": False,
        }

    monkeypatch.setattr(rp, "_independent_validation", _fake_mismatch)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions)
    assert result["status"] == "validation_failed"
    assert result["recovery_decisions"] is None
    assert result["status"] != "optimal"


# ============================================================
# Budget handling
# ============================================================

def test_budget_too_tight_is_reported_as_no_solution_not_a_degraded_plan(flat_ml_predictions):
    config = rp.RecoveryPipelineConfig(budget_usd=0.01)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions, config=config)
    assert result["status"] == "no_solution"
    assert result["recovery_decisions"] is None


def test_generous_budget_does_not_affect_optimal_result(flat_ml_predictions):
    config = rp.RecoveryPipelineConfig(budget_usd=1_000_000.0)
    result = rp.run_recovery_pipeline(ml_predictions=flat_ml_predictions, config=config)
    assert result["status"] == "optimal"
