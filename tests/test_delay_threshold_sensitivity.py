"""Focused tests for Task 3 (scripts/run_delay_threshold_sensitivity.py).

These exercise, independently of a full solve where practical:
  - the in-memory threshold override mechanism (overrides ONLY
    max_permitted_delay_min, never the on-disk default, never the cost
    columns, never required_aircraft_type);
  - that the production default (60 min, on disk) is unaffected by the
    override helper existing;
  - that each of the four experiment thresholds is passed correctly into
    C9's actual model coefficients (not just into inputs.flight_params);
  - that the four experiment cases (30/60/90/120) solve to Optimal and
    produce internally consistent, independently-revalidated recovery
    plans (reusing extract_and_validate_solution's own C1-C10 checks,
    which is the pipeline's own confirmation that C9 used the overridden
    L_i correctly);
  - that flights.csv / aircraft.csv / milp_flight_params.csv are never
    modified on disk by any of this.
"""
from __future__ import annotations

import hashlib

import pandas as pd
import pytest

import src.optimization.milp_inputs as milp_inputs_mod
from src.optimization.milp_inputs import assemble_milp_inputs, load_milp_flight_params
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_model import build_milp_model, extract_and_validate_solution, solve_milp_model

from scripts.run_delay_threshold_sensitivity import (
    DEFAULT_THRESHOLD_MIN,
    F001_IMPOSED_DELAY_MIN,
    MILP_FLIGHT_PARAMS_PATH,
    THRESHOLDS,
    make_patched_load_flights,
    make_patched_load_milp_flight_params,
    run_case,
)

EXPECTED_FLIGHT_COUNT = 16


def file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Experiment case definition
# ---------------------------------------------------------------------------

def test_experiment_thresholds_are_30_60_90_120():
    assert THRESHOLDS == [30, 60, 90, 120]


def test_default_threshold_is_60_on_disk():
    """Guards the requirement that the production default is never changed:
    the on-disk milp_flight_params.csv must still read 60 for every flight,
    independent of anything this experiment script does in memory."""
    params = load_milp_flight_params()
    assert (params["max_permitted_delay_min"] == DEFAULT_THRESHOLD_MIN).all()


# ---------------------------------------------------------------------------
# Override mechanism (unit-level, no solve)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threshold", [30, 60, 90, 120])
def test_threshold_override_changes_only_the_threshold_column(threshold):
    original_loader = milp_inputs_mod.load_milp_flight_params
    patched = make_patched_load_milp_flight_params(threshold, original_loader)

    base = original_loader()
    overridden = patched()

    assert (overridden["max_permitted_delay_min"] == threshold).all()
    assert len(overridden) == EXPECTED_FLIGHT_COUNT

    for col in ["flight_id", "required_aircraft_type", "cancellation_cost_usd", "delay_cost_per_min_usd"]:
        pd.testing.assert_series_equal(overridden[col], base[col])


def test_threshold_override_does_not_touch_disk():
    before_hash = file_sha256(MILP_FLIGHT_PARAMS_PATH)
    original_loader = milp_inputs_mod.load_milp_flight_params
    patched = make_patched_load_milp_flight_params(30, original_loader)
    _ = patched()  # calling the patched loader must not write anything
    after_hash = file_sha256(MILP_FLIGHT_PARAMS_PATH)
    assert before_hash == after_hash


def test_f001_delay_override_changes_only_f001():
    original_loader = milp_inputs_mod.load_flights
    patched = make_patched_load_flights(F001_IMPOSED_DELAY_MIN, original_loader)

    base = original_loader()
    overridden = patched()

    f001_mask = overridden["flight_id"] == "F001"
    assert int(overridden.loc[f001_mask, "initial_delay_minutes"].iloc[0]) == F001_IMPOSED_DELAY_MIN

    other_mask = ~f001_mask
    pd.testing.assert_series_equal(
        overridden.loc[other_mask, "initial_delay_minutes"].reset_index(drop=True),
        base.loc[other_mask, "initial_delay_minutes"].reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Threshold propagates correctly into assembled inputs and into C9 itself
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threshold", [30, 60, 90, 120])
def test_threshold_propagates_into_assembled_inputs(threshold):
    from unittest.mock import patch

    original_load_flight_params = milp_inputs_mod.load_milp_flight_params
    patched_load_flight_params = make_patched_load_milp_flight_params(threshold, original_load_flight_params)

    flights = milp_inputs_mod.load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })

    with patch.object(milp_inputs_mod, "load_milp_flight_params", patched_load_flight_params):
        inputs = assemble_milp_inputs(ml_predictions)

    assert (inputs.flight_params["max_permitted_delay_min"] == threshold).all()


@pytest.mark.parametrize("threshold", [30, 60, 90, 120])
def test_threshold_passed_correctly_into_c9_model_coefficients(threshold):
    """Directly inspects the built pulp constraint (not just inputs.flight_params)
    to confirm L_i = threshold is the actual coefficient/RHS used in C9 for
    every (flight, scenario) -- spot-checked on F001/nominal."""
    from unittest.mock import patch

    original_load_flights = milp_inputs_mod.load_flights
    original_load_flight_params = milp_inputs_mod.load_milp_flight_params
    patched_load_flights = make_patched_load_flights(F001_IMPOSED_DELAY_MIN, original_load_flights)
    patched_load_flight_params = make_patched_load_milp_flight_params(threshold, original_load_flight_params)

    base_flights = original_load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": base_flights["flight_id"],
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })

    with patch.object(milp_inputs_mod, "load_flights", patched_load_flights), \
         patch.object(milp_inputs_mod, "load_milp_flight_params", patched_load_flight_params):
        inputs = assemble_milp_inputs(ml_predictions)

    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, _variables = build_milp_model(inputs, arcs=arcs)

    c9 = model.get_constraint_by_name("soft_delay_threshold_F001_nominal")
    c9_str = str(c9)
    assert c9_str.startswith(f"{threshold}*cancel_F001")
    assert c9_str.endswith(f"<= {threshold}")


def test_default_60_still_used_when_not_overridden():
    """Without any override, assemble_milp_inputs must still see L_i=60 for
    every flight (confirms the override helper is opt-in, not a global
    side effect of importing the experiment script)."""
    flights = milp_inputs_mod.load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.30,
        "cancellation_probability": 0.02,
    })
    inputs = assemble_milp_inputs(ml_predictions)
    assert (inputs.flight_params["max_permitted_delay_min"] == DEFAULT_THRESHOLD_MIN).all()


# ---------------------------------------------------------------------------
# Full case integration: Optimal, internally consistent, data untouched
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("threshold", [30, 60, 90, 120])
def test_run_case_reaches_optimal_and_validates(threshold):
    result = run_case(threshold)
    assert result["solver_status"] == "Optimal"
    assert result["threshold_min"] == threshold
    assert result["f001_imposed_delay_min"] == F001_IMPOSED_DELAY_MIN
    assert result["f001_direct_excess_before_propagation_min"] == max(0, F001_IMPOSED_DELAY_MIN - threshold)
    # extract_and_validate_solution (called inside run_case) independently
    # re-checks C1-C10, C9 included, against inputs.flight_params -- a
    # RuntimeError/ValueError here would have already surfaced as a test
    # failure above, so reaching this point is itself part of the check.
    assert result["rotation_violations"] == 0
    assert result["rotation_missing_info"] == 0
    assert result["flight_check_failures"] == 0


def test_scenario_weights_identical_across_all_thresholds():
    results = [run_case(t) for t in THRESHOLDS]
    reference = results[0]["scenario_weights"]
    for r in results[1:]:
        assert set(r["scenario_weights"]) == set(reference)
        for name, w in reference.items():
            assert abs(r["scenario_weights"][name] - w) < 1e-9


def test_objective_is_non_increasing_as_threshold_increases():
    """A lower L_i reclassifies the same delay as (more expensive) excess
    delay, so -- holding assignment/cancellation decisions fixed or better
    -- the objective should not increase as L_i increases."""
    results = {t: run_case(t) for t in THRESHOLDS}
    objectives = [results[t]["objective_usd"] for t in sorted(THRESHOLDS)]
    for earlier, later in zip(objectives, objectives[1:]):
        assert later <= earlier + 1e-6


def test_run_case_does_not_modify_flights_or_milp_flight_params_csv():
    from src.optimization.milp_inputs import FLIGHTS_PATH

    flights_hash_before = file_sha256(FLIGHTS_PATH)
    params_hash_before = file_sha256(MILP_FLIGHT_PARAMS_PATH)

    run_case(30)

    assert file_sha256(FLIGHTS_PATH) == flights_hash_before
    assert file_sha256(MILP_FLIGHT_PARAMS_PATH) == params_hash_before


def test_production_default_still_60_after_full_experiment_run():
    """End-to-end guard: after running every experiment case, the on-disk
    default is still 60 for every flight (never permanently changed)."""
    for threshold in THRESHOLDS:
        run_case(threshold)
    params = load_milp_flight_params()
    assert (params["max_permitted_delay_min"] == DEFAULT_THRESHOLD_MIN).all()
