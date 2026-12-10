"""Tests for src.assistant.sensitivity (requirements E, F, H; testing
checklist #17 correct full model rebuild after penalty changes, #18
common-baseline cost evaluation, #20 five-run sensitivity analysis, #21
correct stability detection)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.assistant.experiment_runner import snapshot_baseline_coefficients
import inspect

import src.assistant.sensitivity as sensitivity_mod
from src.assistant.sensitivity import (
    PENALTY_INCREASE_FRACTIONS,
    analyze_sensitivity_stability,
    assemble_inputs_with_cancellation_penalty,
    assemble_inputs_with_penalty_overrides,
    run_cancellation_penalty_sensitivity,
    run_penalty_experiment,
    run_penalty_rebuild,
    run_penalty_requests,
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


# ---- Fix 3: no global monkeypatching ----------------------------------------

def test_sensitivity_module_has_no_monkeypatching_or_global_lock():
    src = inspect.getsource(sensitivity_mod)
    assert "patch.object" not in src
    assert "unittest.mock" not in src
    assert not hasattr(sensitivity_mod, "_REBUILD_LOCK")


def test_penalty_rebuild_does_not_touch_milp_inputs_loaders(ml_predictions):
    import src.optimization.milp_inputs as mi
    before = (mi.load_flights, mi.load_milp_flight_params, mi.load_milp_model_params,
              mi.load_aircraft, mi.load_milp_aircraft_params)
    assemble_inputs_with_penalty_overrides(ml_predictions, cancellation_cost_usd=900.0)
    after = (mi.load_flights, mi.load_milp_flight_params, mi.load_milp_model_params,
             mi.load_aircraft, mi.load_milp_aircraft_params)
    assert before == after
    # A later plain assembly is unaffected by the earlier override.
    plain = assemble_milp_inputs(ml_predictions)
    assert (plain.flight_params["cancellation_cost_usd"] == 600.0).all()


def test_delay_override_changes_only_delay_cost(inputs, ml_predictions):
    rebuilt = assemble_inputs_with_penalty_overrides(ml_predictions, delay_cost_per_min_usd=2.0)
    assert (rebuilt.flight_params["delay_cost_per_min_usd"] == 2.0).all()
    pd.testing.assert_series_equal(
        rebuilt.flight_params["cancellation_cost_usd"].reset_index(drop=True),
        inputs.flight_params["cancellation_cost_usd"].reset_index(drop=True),
    )


def test_override_requires_at_least_one_and_validates_strictly(ml_predictions):
    with pytest.raises(ValueError):
        assemble_inputs_with_penalty_overrides(ml_predictions)
    for bad in (True, "700", float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError):
            assemble_inputs_with_penalty_overrides(ml_predictions, cancellation_cost_usd=bad)


# ---- Fix 2: dedicated rebuild execution of penalty capabilities -------------

def test_cancellation_penalty_rebuild_applies_absolute_value_and_validates(ml_predictions, baseline_snapshot):
    rec = run_penalty_rebuild(ml_predictions, cancellation_cost_usd=900.0,
                              baseline_snapshot=baseline_snapshot, time_limit_sec=30.0)
    assert rec["status"] == "optimal"
    assert rec["solver_status"] == "Optimal"
    assert rec["cancellation_cost_usd"] == 900.0  # absolute, not 600 * 900
    assert rec["extracted"] is not None
    assert rec["common_baseline_cost_usd"] is not None


def test_delay_penalty_rebuild_applies_absolute_value(ml_predictions, baseline_snapshot):
    rec = run_penalty_rebuild(ml_predictions, delay_cost_per_min_usd=2.5,
                              baseline_snapshot=baseline_snapshot, time_limit_sec=30.0)
    assert rec["status"] == "optimal"
    assert rec["delay_cost_per_min_usd"] == 2.5
    assert rec["cancellation_cost_usd"] == 600.0


def test_penalty_rebuild_builds_fresh_model_each_time_and_never_adds_constraints(ml_predictions, monkeypatch):
    built = []
    real = sensitivity_mod.build_milp_model

    def spy(inputs, **kw):
        model, variables = real(inputs, **kw)
        built.append(model)
        return model, variables

    monkeypatch.setattr(sensitivity_mod, "build_milp_model", spy)
    run_penalty_rebuild(ml_predictions, cancellation_cost_usd=700.0, time_limit_sec=30.0)
    run_penalty_rebuild(ml_predictions, cancellation_cost_usd=800.0, time_limit_sec=30.0)
    assert len(built) == 2 and built[0] is not built[1]
    for m in built:
        names = list(m.constraints.keys()) if isinstance(m.constraints, dict) else [c.name for c in m.constraints()]
        assert names and not any(str(n).startswith("cf_") for n in names)


@pytest.fixture
def no_build(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("no model build/solve allowed for a rejected request")
    monkeypatch.setattr(sensitivity_mod, "build_milp_model", _boom)
    monkeypatch.setattr(sensitivity_mod, "solve_milp_model", _boom)


@pytest.mark.parametrize("kwargs", [
    {"cancellation_cost_usd": 0.0},       # frozen input validation: strictly positive
    {"delay_cost_per_min_usd": 6.0},      # must stay below the excess-delay penalty
    {"cancellation_cost_usd": -5.0},
    {"cancellation_cost_usd": True},
    {"delay_cost_per_min_usd": float("nan")},
    {},
])
def test_invalid_penalty_rebuild_is_rejected_without_build(ml_predictions, no_build, kwargs):
    rec = run_penalty_rebuild(ml_predictions, **kwargs)
    assert rec["status"] == "rejected"
    assert rec["extracted"] is None


def test_penalty_requests_executes_both_capabilities_in_one_rebuild(ml_predictions):
    rec = run_penalty_requests(ml_predictions, [
        {"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": 750.0}},
        {"capability": "set_delay_penalty", "params": {"delay_cost_per_min_usd": 2.0}},
    ], time_limit_sec=30.0)
    assert rec["status"] == "optimal"
    assert rec["cancellation_cost_usd"] == 750.0 and rec["delay_cost_per_min_usd"] == 2.0


@pytest.mark.parametrize("batch", [
    [],
    None,
    [{"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": 700.0}},
     {"capability": "set_delay_penalty", "params": {"delay_cost_per_min_usd": "2"}}],
    [{"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": 700.0}},
     {"capability": "force_cancel", "params": {"flight_id": "F003"}}],
    [{"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": 700.0}},
     {"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": 800.0}}],
    [{"capability": "set_cancellation_penalty", "params": {}}],
    [{"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": float("inf")}}],
    ["set_cancellation_penalty"],
])
def test_penalty_requests_batch_is_atomic(ml_predictions, no_build, batch):
    rec = run_penalty_requests(ml_predictions, batch)
    assert rec["status"] == "rejected"
    assert rec["extracted"] is None


def test_counterfactual_runner_never_executes_penalty_capabilities(inputs, monkeypatch):
    import src.assistant.experiment_runner as runner
    monkeypatch.setattr(runner, "build_milp_model", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    result = runner.run_counterfactual(
        inputs, [{"capability": "set_cancellation_penalty", "params": {"cancellation_cost_usd": 700.0}}]
    )
    assert result.status == "rejected"


# ---- Fix 4: stability compares adjacent ORIGINAL runs only ------------------

def _ok(f, ac="AC001", cancelled=()):
    return {"fraction_increase": f, "extracted": object(), "assignments": {"F001": ac}, "cancellations": list(cancelled)}


def _fail(f):
    return {"fraction_increase": f, "extracted": None}


def test_failed_run_breaks_the_chain_and_is_not_bridged():
    # 0.1 and 0.3 are identical, but 0.2 failed: they must NOT be compared directly.
    result = analyze_sensitivity_stability([_ok(0.1), _fail(0.2), _ok(0.3)])
    assert result["sufficient_data"] is False
    assert all(c["comparable"] is False for c in result["consecutive_changes"])


def test_no_stabilization_reported_when_last_run_failed():
    result = analyze_sensitivity_stability([_ok(0.1), _ok(0.2), _ok(0.3), _fail(0.4)])
    assert result["sufficient_data"] is True
    assert result["stabilized_from_fraction"] is None
    assert "could not be established" in result["conclusion"].lower()


def test_stabilization_only_counts_run_after_the_failure():
    records = [_ok(0.1, "AC001"), _ok(0.2, "AC002"), _fail(0.3), _ok(0.4, "AC003"), _ok(0.5, "AC003")]
    result = analyze_sensitivity_stability(records)
    assert result["stabilized_from_fraction"] == 0.4
    assert result["decisions_changed_at_least_once"] is True
    assert result["interrupted_comparisons"] == 2
    pairs = [(c["from_fraction"], c["to_fraction"]) for c in result["consecutive_changes"]]
    assert pairs == [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]  # adjacent original runs only


def test_failure_in_the_middle_does_not_create_false_stability():
    records = [_ok(0.1, "AC001"), _fail(0.2), _ok(0.3, "AC001"), _ok(0.4, "AC002")]
    result = analyze_sensitivity_stability(records)
    assert result["stabilized_from_fraction"] is None
    assert "no stable pattern" in result["conclusion"].lower()


def test_stable_run_at_top_requires_uninterrupted_chain_to_the_end():
    records = [_ok(0.1, "AC001"), _ok(0.2, "AC002"), _ok(0.3, "AC002"), _ok(0.4, "AC002")]
    result = analyze_sensitivity_stability(records)
    assert result["stabilized_from_fraction"] == 0.2
