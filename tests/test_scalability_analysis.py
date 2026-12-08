"""Focused tests for Task 8: Scalability Analysis.

Covers:
  - Correct generated network sizes for every CONFIGURATIONS entry.
  - Unique flight and aircraft IDs.
  - Airport connectivity (consecutive flights on the same aircraft connect).
  - Aircraft-type compatibility (required_aircraft_type matches the
    originally-assigned aircraft's type).
  - Valid rotation structure (closed loop, turnaround buffer respected) --
    reusing the existing `validate_network` checker.
  - Deterministic generation (same seed -> identical network).
  - Benchmark result handling: a real small end-to-end solve, and safe
    handling of a missing incumbent / solver exception without fabricating
    results.
"""
from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import pytest

from src.optimization.generate_synthetic_network import (
    SCALED_LEGS_PER_AIRCRAFT,
    SCALED_MIN_TURNAROUND_MIN,
    build_scaled_milp_params,
    generate_scaled_network,
    validate_network,
)
from scripts.run_scalability_analysis import (
    CONFIGURATIONS,
    RESULT_COLUMNS,
    run_configuration,
)


# ---------------------------------------------------------------------------
# Network generation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("label,num_flights,num_aircraft", CONFIGURATIONS)
def test_generated_network_sizes_match_configuration(label, num_flights, num_aircraft):
    aircraft_df, flights_df = generate_scaled_network(num_flights, num_aircraft)
    assert len(aircraft_df) == num_aircraft
    assert len(flights_df) == num_flights
    assert num_flights == num_aircraft * SCALED_LEGS_PER_AIRCRAFT


def test_rejects_inconsistent_flight_aircraft_ratio():
    with pytest.raises(ValueError):
        generate_scaled_network(num_flights=17, num_aircraft=4)


@pytest.mark.parametrize("label,num_flights,num_aircraft", CONFIGURATIONS)
def test_unique_flight_and_aircraft_ids(label, num_flights, num_aircraft):
    aircraft_df, flights_df = generate_scaled_network(num_flights, num_aircraft)
    assert not flights_df["flight_id"].duplicated().any()
    assert not aircraft_df["aircraft_id"].duplicated().any()
    assert flights_df["flight_id"].nunique() == num_flights
    assert aircraft_df["aircraft_id"].nunique() == num_aircraft


@pytest.mark.parametrize("label,num_flights,num_aircraft", CONFIGURATIONS)
def test_airport_connectivity_between_consecutive_flights(label, num_flights, num_aircraft):
    aircraft_df, flights_df = generate_scaled_network(num_flights, num_aircraft)
    for aircraft_id, rotation in flights_df.groupby("aircraft_id"):
        rotation = rotation.sort_values("scheduled_departure_utc")
        previous = None
        for _, current in rotation.iterrows():
            if previous is not None:
                assert previous["destination"] == current["origin"], (
                    f"{aircraft_id}: {previous['flight_id']} -> {current['flight_id']} "
                    "does not connect."
                )
            previous = current
    # Closed loop: each aircraft's rotation returns to its own home base.
    home_base = aircraft_df.set_index("aircraft_id")["home_base"]
    for aircraft_id, rotation in flights_df.groupby("aircraft_id"):
        rotation = rotation.sort_values("scheduled_departure_utc")
        assert rotation.iloc[-1]["destination"] == home_base[aircraft_id]
        assert rotation.iloc[0]["origin"] == home_base[aircraft_id]


@pytest.mark.parametrize("label,num_flights,num_aircraft", CONFIGURATIONS)
def test_aircraft_type_compatibility(label, num_flights, num_aircraft):
    aircraft_df, flights_df = generate_scaled_network(num_flights, num_aircraft)
    _, flight_params_df, _ = build_scaled_milp_params(aircraft_df, flights_df)

    type_by_aircraft = aircraft_df.set_index("aircraft_id")["aircraft_type"]
    required_type = flight_params_df.set_index("flight_id")["required_aircraft_type"]
    assigned_aircraft = flights_df.set_index("flight_id")["aircraft_id"]

    for flight_id, aircraft_id in assigned_aircraft.items():
        assert required_type[flight_id] == type_by_aircraft[aircraft_id], (
            f"{flight_id}: required_aircraft_type does not match the type of "
            f"its originally-assigned aircraft {aircraft_id}."
        )
    assert set(aircraft_df["aircraft_type"]) == {"A320", "B737"}


@pytest.mark.parametrize("label,num_flights,num_aircraft", CONFIGURATIONS)
def test_valid_rotation_structure_via_existing_validator(label, num_flights, num_aircraft):
    """Reuses the existing `validate_network` checker (duplicate IDs, known
    aircraft, positive duration, airport continuity, sufficient turnaround)
    against generated networks of every configured size."""
    aircraft_df, flights_df = generate_scaled_network(num_flights, num_aircraft)
    # Must not raise.
    validate_network(aircraft_df, flights_df)

    # Turnaround buffer must exceed min_turnaround_min for every rotation.
    turnaround_required = aircraft_df.set_index("aircraft_id")["min_turnaround_min"]
    for aircraft_id, rotation in flights_df.groupby("aircraft_id"):
        rotation = rotation.sort_values("scheduled_departure_utc")
        previous = None
        for _, current in rotation.iterrows():
            if previous is not None:
                gap_min = (
                    current["scheduled_departure_utc"] - previous["scheduled_arrival_utc"]
                ).total_seconds() / 60
                assert gap_min >= turnaround_required[aircraft_id]
                assert gap_min >= SCALED_MIN_TURNAROUND_MIN
            previous = current


def test_valid_rotation_structure_rejected_when_turnaround_too_short():
    """Sanity-checks that the reused validator actually catches invalid
    rotations (not a vacuously-passing check): shrinking the turnaround
    buffer below min_turnaround_min must raise."""
    aircraft_df, flights_df = generate_scaled_network(16, 4)
    broken = flights_df.copy()
    # Pull the second flight of the first aircraft's rotation forward so it
    # departs immediately after the first flight's arrival (no turnaround).
    first_aircraft = aircraft_df.iloc[0]["aircraft_id"]
    rotation = broken[broken["aircraft_id"] == first_aircraft].sort_values(
        "scheduled_departure_utc"
    )
    second_flight_id = rotation.iloc[1]["flight_id"]
    first_arrival = rotation.iloc[0]["scheduled_arrival_utc"]
    broken.loc[broken["flight_id"] == second_flight_id, "scheduled_departure_utc"] = first_arrival
    with pytest.raises(ValueError):
        validate_network(aircraft_df, broken)


@pytest.mark.parametrize("label,num_flights,num_aircraft", CONFIGURATIONS)
def test_deterministic_generation(label, num_flights, num_aircraft):
    aircraft_a, flights_a = generate_scaled_network(num_flights, num_aircraft, seed=42)
    aircraft_b, flights_b = generate_scaled_network(num_flights, num_aircraft, seed=42)
    assert aircraft_a.equals(aircraft_b)
    assert flights_a.equals(flights_b)

    _, flight_params_a, model_params_a = build_scaled_milp_params(aircraft_a, flights_a)
    _, flight_params_b, model_params_b = build_scaled_milp_params(aircraft_b, flights_b)
    assert flight_params_a.equals(flight_params_b)
    assert model_params_a == model_params_b


def test_different_seeds_can_produce_different_networks():
    _, flights_seed1 = generate_scaled_network(32, 8, seed=1)
    _, flights_seed2 = generate_scaled_network(32, 8, seed=2)
    assert not flights_seed1["origin"].equals(flights_seed2["origin"]) or not flights_seed1[
        "destination"
    ].equals(flights_seed2["destination"])


def test_single_operating_date_across_all_configurations():
    for _, num_flights, num_aircraft in CONFIGURATIONS:
        _, flights_df = generate_scaled_network(num_flights, num_aircraft)
        dates = flights_df["scheduled_departure_utc"].dt.strftime("%Y-%m-%d").unique().tolist()
        assert dates == ["2026-06-15"]


# ---------------------------------------------------------------------------
# Benchmark result handling
# ---------------------------------------------------------------------------

def test_run_configuration_baseline_solves_to_optimal_and_validates():
    """Real, small end-to-end run through the unmodified MILP pipeline --
    not mocked -- confirming the benchmark harness itself works correctly
    on a configuration that is known to solve quickly."""
    row = run_configuration("Baseline", 16, 4, time_limit_sec=60.0)

    assert row["error"] is None
    assert row["num_flights"] == 16
    assert row["num_aircraft"] == 4
    assert row["num_arcs"] is not None and row["num_arcs"] > 0
    assert row["num_variables"] is not None and row["num_variables"] > 0
    assert row["num_constraints"] is not None and row["num_constraints"] > 0
    assert row["model_construction_time_sec"] is not None
    assert row["solver_runtime_sec"] is not None
    assert row["total_runtime_sec"] is not None
    assert row["solver_status"] == "Optimal"
    assert row["objective_usd"] is not None and row["objective_usd"] > 0
    assert row["validation_status"] == "passed"
    assert set(row.keys()) == set(RESULT_COLUMNS)


def test_run_configuration_handles_missing_incumbent_without_fabrication():
    """Simulates a solver timeout with no incumbent (has_solution=False) by
    patching solve_milp_model, and asserts the benchmark records this
    safely: no fabricated objective, no fabricated validation success, and
    no exception propagates."""
    fake_solve_result = {
        "status": "Error",
        "has_solution": False,
        "objective_usd": None,
        "solve_time_sec": 60.0,
        "raw_stats": None,
    }
    with patch("scripts.run_scalability_analysis.solve_milp_model", return_value=fake_solve_result):
        row = run_configuration("Baseline", 16, 4, time_limit_sec=1.0)

    assert row["error"] is None
    assert row["solver_status"] == "Error"
    assert row["objective_usd"] is None
    assert row["mip_gap_pct"] is None
    assert row["validation_status"] == "skipped_no_incumbent"


def test_run_configuration_handles_timeout_with_incumbent():
    """Simulates a time-limited solve that DID return an incumbent (the
    real behavior observed for the Extended configuration): objective and
    gap should be populated, and validation should still run against the
    real model/variables."""

    class _FakeStats:
        status_str = "TimeLimit"
        gap_rel = 0.2001

    def _fake_solve(model, time_limit_sec=None, msg=False):
        real_result = _REAL_SOLVE(model, time_limit_sec=time_limit_sec, msg=msg)
        real_result = dict(real_result)
        real_result["status"] = "Feasible"
        real_result["raw_stats"] = _FakeStats()
        return real_result

    from src.optimization.milp_model import solve_milp_model as _REAL_SOLVE

    with patch("scripts.run_scalability_analysis.solve_milp_model", _fake_solve):
        row = run_configuration("Baseline", 16, 4, time_limit_sec=60.0)

    assert row["error"] is None
    assert row["solver_status"] == "Feasible"
    assert row["solver_raw_status"] == "TimeLimit"
    assert row["mip_gap_pct"] == pytest.approx(20.01, abs=0.01)
    assert row["objective_usd"] is not None
    assert row["validation_status"] == "passed"


def test_run_configuration_records_solver_exception_safely():
    """A hard solver failure (e.g. an unexpected exception) must be
    recorded in the `error` field, not raised, so one bad configuration
    does not abort the rest of the benchmark."""
    with patch(
        "scripts.run_scalability_analysis.solve_milp_model",
        side_effect=RuntimeError("solver crashed"),
    ):
        row = run_configuration("Baseline", 16, 4, time_limit_sec=1.0)

    assert row["error"] is not None
    assert "solve_failed" in row["error"]
    assert row["objective_usd"] is None
    assert row["validation_status"] is None


def test_run_configuration_never_fabricates_objective_on_generation_failure():
    with patch(
        "scripts.run_scalability_analysis.generate_scaled_network",
        side_effect=ValueError("bad config"),
    ):
        row = run_configuration("Bogus", 17, 4)

    assert row["error"] is not None
    assert "network_generation_failed" in row["error"]
    assert row["objective_usd"] is None
    assert row["num_arcs"] is None
