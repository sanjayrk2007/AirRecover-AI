"""Tests for src.assistant.recovery_context (requirement A; testing
checklist #1 recovery context generation, #22 feasible-but-not-optimal
status handling, #24 llm_explanation remains None)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.assistant.experiment_runner import snapshot_baseline_coefficients
from src.assistant.recovery_context import build_recovery_context
from src.optimization import recovery_pipeline as rp
from src.optimization.milp_inputs import assemble_milp_inputs, load_flights
from src.optimization.recovery_pipeline import RecoveryPipelineConfig, run_recovery_pipeline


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
def optimal_pipeline_result(ml_predictions):
    return run_recovery_pipeline(ml_predictions=ml_predictions)


# ---- #1: recovery context generation ----------------------------------------

def test_context_has_every_required_section(optimal_pipeline_result, inputs):
    snap = snapshot_baseline_coefficients(inputs)
    ctx = build_recovery_context(optimal_pipeline_result, baseline_snapshot=snap)

    required_sections = {
        "context_version", "scenario_and_run_metadata", "pipeline_status",
        "explanation_eligibility", "validation_metadata", "evidence_registry",
        "flight_and_aircraft_identifiers", "ml_predictions_and_confidence",
        "original_aircraft_assignments", "optimized_aircraft_assignments",
        "cancellation_decisions", "scenario_specific_delays",
        "solver_status_and_diagnostics", "independent_validation_results",
        "objective_value_and_cost_breakdown_usd", "scenario_assumptions",
        "baseline_coefficient_snapshot", "model_constraints",
        "supported_capabilities", "llm_explanation",
    }
    assert required_sections <= set(ctx)


def test_context_distinguishes_facts_from_decisions(optimal_pipeline_result):
    ctx = build_recovery_context(optimal_pipeline_result)
    original = ctx["original_aircraft_assignments"]["value"]
    optimized = ctx["optimized_aircraft_assignments"]["value"]
    assert {a["flight_id"] for a in original} == {a["flight_id"] for a in optimized}
    assert "original_aircraft" in original[0]
    assert "assigned_aircraft" in optimized[0]
    assert "original_aircraft" not in optimized[0]
    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is True
    assert ctx["explanation_eligibility"]["solution_class"] == "optimal"
    assert ctx["validation_metadata"]["c1_c10_solution_validation"]["outcome"] == "passed"
    assert ctx["validation_metadata"]["independent_objective_validation"]["status"] == "passed"
    assert ctx["evidence_registry"]["assignments"]["evidence_id"] == "ev-assignments"
    assert ctx["evidence_registry"]["assignments"]["available"] is True
    c1_c10 = ctx["validation_metadata"]["c1_c10_solution_validation"]
    assert "did not directly observe" in c1_c10["reason"]


def test_context_includes_model_constraints_and_capabilities(optimal_pipeline_result):
    ctx = build_recovery_context(optimal_pipeline_result)
    assert "C1" in ctx["model_constraints"]
    assert "C10" in ctx["model_constraints"]
    assert len(ctx["supported_capabilities"]) == 10


def test_context_never_invents_unavailable_baseline_snapshot(optimal_pipeline_result):
    ctx = build_recovery_context(optimal_pipeline_result, baseline_snapshot=None)
    section = ctx["baseline_coefficient_snapshot"]
    assert section["available"] is False
    assert "reason" in section


def test_context_marks_decisions_unavailable_on_infeasible_run(flights):
    # Force an infeasible run: a max-cancellation budget check is a cleaner lever,
    # but the simplest guaranteed-infeasible path here is an impossible scenario --
    # instead, directly exercise an error-shaped pipeline result to test the context
    # builder's own "unavailable" labeling in isolation from the solver.
    error_result = {
        "status": "infeasible",
        "message": "No feasible plan.",
        "failed_stage": "milp_solve",
        "run_metadata": {"pipeline_version": "test"},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": {"solver_status": "Infeasible", "has_solution": False},
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }
    ctx = build_recovery_context(error_result)
    assert ctx["original_aircraft_assignments"]["available"] is False
    assert ctx["cancellation_decisions"]["available"] is False
    assert ctx["independent_validation_results"]["available"] is False
    assert ctx["scenario_assumptions"]["available"] is False
    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is False
    assert ctx["explanation_eligibility"]["solution_class"] is None
    assert ctx["validation_metadata"]["c1_c10_solution_validation"]["outcome"] == "not_performed"
    assert ctx["validation_metadata"]["independent_objective_validation"]["status"] == "not_performed"
    # Solver diagnostics WERE available even though the run failed -- must not be hidden.
    assert ctx["solver_status_and_diagnostics"]["available"] is True
    registry = ctx["evidence_registry"]
    assert registry["solver_status"]["available"] is True
    assert registry["assignments"]["available"] is False
    assert registry["cancellations"]["available"] is False
    assert registry["scenario_delays"]["available"] is False
    assert registry["objective_and_costs"]["available"] is False


def test_individual_evidence_availability_tracks_its_source_fields():
    pipeline_result = {
        "status": "optimal",
        "message": "Synthetic context.",
        "failed_stage": None,
        "run_metadata": {},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": None,
        "recovery_decisions": {
            "aircraft_assignments": [
                {
                    "flight_id": "F1",
                    "original_aircraft": "A1",
                    "assigned_aircraft": "A1",
                    "reassigned": False,
                }
            ],
        },
        "llm_explanation": None,
    }
    ctx = build_recovery_context(pipeline_result)
    registry = ctx["evidence_registry"]

    assert registry["solver_status"]["available"] is False
    assert registry["assignments"]["available"] is True
    assert registry["cancellations"]["available"] is False
    assert registry["scenario_delays"]["available"] is False
    assert registry["objective_and_costs"]["available"] is False
    assert ctx["cancellation_decisions"]["available"] is False
    assert ctx["scenario_specific_delays"]["available"] is False
    assert ctx["objective_value_and_cost_breakdown_usd"]["available"] is False
    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is True
    assert ctx["explanation_eligibility"]["evidence_ids"] == ["ev-assignments"]


def test_usable_optimal_assignment_evidence_is_filtered_from_eligibility():
    pipeline_result = {
        "status": "optimal",
        "message": "Verified optimal result.",
        "failed_stage": None,
        "run_metadata": {},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": {
            "solver_status": "Optimal",
            "has_solution": True,
            "objective_usd": 100.0,
            "solve_time_sec": 0.1,
            "time_limit_sec": 60.0,
        },
        "independent_validation": {
            "performed": True,
            "matches_within_tolerance": True,
        },
        "recovery_decisions": {
            "aircraft_assignments": [
                {
                    "flight_id": "F1",
                    "original_aircraft": "A1",
                    "assigned_aircraft": "A1",
                    "reassigned": False,
                }
            ],
        },
        "llm_explanation": None,
    }
    ctx = build_recovery_context(pipeline_result)

    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is True
    assert ctx["explanation_eligibility"]["solution_class"] == "optimal"
    assert ctx["explanation_eligibility"]["evidence_ids"] == ["ev-assignments"]
    assert ctx["evidence_registry"]["assignments"]["available"] is True
    assert ctx["evidence_registry"]["cancellations"]["available"] is False
    assert ctx["evidence_registry"]["scenario_delays"]["available"] is False
    assert ctx["evidence_registry"]["objective_and_costs"]["available"] is False


def test_constraint_validation_failure_is_explicit_and_not_inferred_from_status():
    pipeline_result = {
        "status": "validation_failed",
        "message": "Extracted solution failed independent constraint validation.",
        "failed_stage": "constraint_validation",
        "run_metadata": {},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": None,
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }
    ctx = build_recovery_context(pipeline_result)
    c1_c10 = ctx["validation_metadata"]["c1_c10_solution_validation"]

    assert c1_c10["outcome"] == "failed"
    assert c1_c10["stage"] == "constraint_validation"
    assert c1_c10["source"] == "failed_stage"
    assert ctx["evidence_registry"]["c1_c10_validation"]["available"] is True


def test_success_status_without_decisions_does_not_infer_c1_c10_success():
    pipeline_result = {
        "status": "optimal",
        "message": "Incomplete synthetic result.",
        "failed_stage": None,
        "run_metadata": {},
        "ml_predictions": None,
        "scenario_assumptions": None,
        "solver_diagnostics": {"solver_status": "Optimal", "has_solution": True},
        "independent_validation": None,
        "recovery_decisions": None,
        "llm_explanation": None,
    }
    ctx = build_recovery_context(pipeline_result)
    c1_c10 = ctx["validation_metadata"]["c1_c10_solution_validation"]

    assert c1_c10["outcome"] == "not_performed"
    assert c1_c10["stage"] == "not_reached"
    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is False


# ---- #22: feasible-but-not-optimal status handling --------------------------

def test_feasible_not_proven_optimal_is_never_relabeled_optimal(ml_predictions):
    tight_config = RecoveryPipelineConfig(time_limit_sec=0.001)
    result = run_recovery_pipeline(ml_predictions=ml_predictions, config=tight_config)
    assert result["status"] in ("optimal", "feasible_not_proven_optimal", "no_solution", "solver_error")
    if result["status"] == "feasible_not_proven_optimal":
        ctx = build_recovery_context(result)
        assert ctx["pipeline_status"]["status"] == "feasible_not_proven_optimal"
        assert "not proven optimal" in result["message"].lower() or "not" in result["message"].lower()
        assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is True
        assert ctx["explanation_eligibility"]["solution_class"] == "feasible_not_proven_optimal"
        assert ctx["validation_metadata"]["c1_c10_solution_validation"]["outcome"] == "passed"


def test_context_validation_failure_is_not_explanation_eligible(ml_predictions, monkeypatch):
    def fake_mismatch(extracted, inputs, config):
        return {
            "performed": True,
            "solver_objective_usd": 100.0,
            "independent_objective_usd": 999.0,
            "absolute_difference_usd": 899.0,
            "tolerance_usd": 1.0,
            "matches_within_tolerance": False,
        }

    monkeypatch.setattr(rp, "_independent_validation", fake_mismatch)
    result = rp.run_recovery_pipeline(ml_predictions=ml_predictions)
    ctx = build_recovery_context(result)

    assert result["status"] == "validation_failed"
    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is False
    assert ctx["explanation_eligibility"]["solution_class"] is None
    assert ctx["validation_metadata"]["c1_c10_solution_validation"]["outcome"] == "passed"
    assert ctx["validation_metadata"]["c1_c10_solution_validation"]["stage"] == "constraint_validation"
    assert ctx["validation_metadata"]["c1_c10_solution_validation"]["source"] == "pipeline_execution"
    assert ctx["validation_metadata"]["independent_objective_validation"]["status"] == "failed"
    assert ctx["validation_metadata"]["independent_objective_validation"]["performed"] is True
    assert ctx["validation_metadata"]["independent_objective_validation"]["matches_within_tolerance"] is False


def test_context_reports_independent_validation_skipped(ml_predictions, monkeypatch):
    def skipped_validation(extracted, inputs, config):
        return {
            "performed": False,
            "reason": "The independent evaluator assumptions did not hold.",
        }

    monkeypatch.setattr(rp, "_independent_validation", skipped_validation)
    result = rp.run_recovery_pipeline(ml_predictions=ml_predictions)
    ctx = build_recovery_context(result)

    assert result["status"] in ("optimal", "feasible_not_proven_optimal")
    assert ctx["explanation_eligibility"]["decision_explanations_allowed"] is True
    independent = ctx["validation_metadata"]["independent_objective_validation"]
    assert independent["status"] == "skipped"
    assert independent["performed"] is False
    assert independent["matches_within_tolerance"] is None


# ---- #24: llm_explanation remains None --------------------------------------

def test_llm_explanation_is_always_none(optimal_pipeline_result):
    assert optimal_pipeline_result["llm_explanation"] is None
    ctx = build_recovery_context(optimal_pipeline_result)
    assert ctx["llm_explanation"] is None
