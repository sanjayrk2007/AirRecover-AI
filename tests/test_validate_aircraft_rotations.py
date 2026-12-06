"""Focused tests for scripts/validate_aircraft_rotations.py.

Covers:
  - Pure-logic unit tests for rotation reconstruction from z/u/v (including
    the "missing information" / broken-chain detection path), using fake
    decision-variable objects -- no solver involved.
  - A pure-logic unit test for the turnaround arithmetic in validate_legs,
    including an engineered case that falls below the 45-minute requirement,
    to confirm the violation is actually detected (real solved data never
    violates this, by construction of the MILP's own constraints, so this
    has to be constructed by hand).
  - End-to-end integration tests that actually re-solve the severe case
    (and, more lightly, all three cases) via the unmodified MILP pipeline,
    asserting the reconstructed rotations match the reported
    cancellations/reassignments and that no violation or missing-information
    row is produced anywhere.
  - A check that flights.csv is untouched by running the pipeline.
"""
from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import validate_aircraft_rotations as var  # noqa: E402


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

class FakeVar:
    """Stand-in for a pulp variable: only `.value()` is used by the script."""

    def __init__(self, value: float):
        self._value = value

    def value(self) -> float:
        return self._value


def make_variables(x: dict, z: dict, u: dict, d: dict | None = None) -> dict:
    return {
        "x": {k: FakeVar(v) for k, v in x.items()},
        "z": {k: FakeVar(v) for k, v in z.items()},
        "u": {k: FakeVar(v) for k, v in u.items()},
        "d": {k: FakeVar(v) for k, v in (d or {}).items()},
    }


# ---------------------------------------------------------------------------
# reconstruct_rotation_chains: pure-logic unit tests
# ---------------------------------------------------------------------------

def test_reconstruct_rotation_chains_simple_complete_chain():
    """Two aircraft, each with a clean 2-flight chain, should reconstruct
    exactly in z/u order."""
    variables = make_variables(
        x={
            ("F1", "AC1"): 1, ("F2", "AC1"): 1,
            ("F3", "AC2"): 1, ("F4", "AC2"): 1,
        },
        z={
            ("F1", "F2", "AC1"): 1,
            ("F3", "F4", "AC2"): 1,
        },
        u={
            ("F1", "AC1"): 1, ("F2", "AC1"): 0,
            ("F3", "AC2"): 1, ("F4", "AC2"): 0,
        },
    )
    rotations = var.reconstruct_rotation_chains(variables)

    assert rotations["AC1"]["complete"] is True
    assert rotations["AC1"]["chain"] == ["F1", "F2"]
    assert rotations["AC2"]["complete"] is True
    assert rotations["AC2"]["chain"] == ["F3", "F4"]


def test_reconstruct_rotation_chains_three_flight_chain_order_preserved():
    """A longer chain must come out in the solver's actual z order, not
    sorted alphabetically or by any other assumption."""
    variables = make_variables(
        x={("FB", "AC1"): 1, ("FA", "AC1"): 1, ("FC", "AC1"): 1},
        z={("FB", "FA", "AC1"): 1, ("FA", "FC", "AC1"): 1},
        u={("FB", "AC1"): 1, ("FA", "AC1"): 0, ("FC", "AC1"): 0},
    )
    rotations = var.reconstruct_rotation_chains(variables)
    assert rotations["AC1"]["chain"] == ["FB", "FA", "FC"]
    assert rotations["AC1"]["complete"] is True


def test_reconstruct_rotation_chains_no_flights_for_aircraft():
    """An aircraft with no x=1 flights at all should report an empty, but
    COMPLETE (trivially feasible, nothing to check), rotation."""
    variables = make_variables(
        x={("F1", "AC1"): 0, ("F1", "AC2"): 1},
        z={},
        u={("F1", "AC2"): 1},
    )
    rotations = var.reconstruct_rotation_chains(variables)
    assert rotations["AC1"]["chain"] == []
    assert rotations["AC1"]["complete"] is True
    assert rotations["AC1"]["expected_length"] == 0


def test_reconstruct_rotation_chains_missing_first_flight_flagged():
    """If an aircraft has assigned flights but no u=1 decision, this must be
    reported as missing information, never silently treated as feasible."""
    variables = make_variables(
        x={("F1", "AC1"): 1, ("F2", "AC1"): 1},
        z={("F1", "F2", "AC1"): 1},
        u={("F1", "AC1"): 0, ("F2", "AC1"): 0},  # no first flight marked
    )
    rotations = var.reconstruct_rotation_chains(variables)
    assert rotations["AC1"]["complete"] is False
    assert "MISSING INFORMATION" in rotations["AC1"]["note"]
    assert rotations["AC1"]["expected_length"] == 2


def test_reconstruct_rotation_chains_broken_chain_flagged():
    """If the z-chain starting from the first flight does not reach every
    flight assigned to that aircraft via x, this must be reported as a
    broken chain, not silently accepted."""
    variables = make_variables(
        x={("F1", "AC1"): 1, ("F2", "AC1"): 1, ("F3", "AC1"): 1},
        z={("F1", "F2", "AC1"): 1},  # F3 assigned via x but never reached
        u={("F1", "AC1"): 1, ("F2", "AC1"): 0, ("F3", "AC1"): 0},
    )
    rotations = var.reconstruct_rotation_chains(variables)
    assert rotations["AC1"]["complete"] is False
    assert "BROKEN CHAIN" in rotations["AC1"]["note"]
    assert rotations["AC1"]["chain"] == ["F1", "F2"]


def test_reconstruct_rotation_chains_cycle_flagged():
    """A cyclic z-chain (which should never happen under a valid MILP
    solution, but must not be silently mis-handled if it did) is detected
    and reported rather than looping forever."""
    variables = make_variables(
        x={("F1", "AC1"): 1, ("F2", "AC1"): 1},
        z={("F1", "F2", "AC1"): 1, ("F2", "F1", "AC1"): 1},
        u={("F1", "AC1"): 1, ("F2", "AC1"): 0},
    )
    rotations = var.reconstruct_rotation_chains(variables)
    assert rotations["AC1"]["complete"] is False
    assert "cycle" in rotations["AC1"]["note"].lower()


# ---------------------------------------------------------------------------
# validate_legs: pure-logic unit tests for the turnaround arithmetic
# ---------------------------------------------------------------------------

def _make_fake_case_result(
    flights_rows: list[dict],
    aircraft_rows: list[dict],
    d_values: dict,
    scenario_names: list[str],
    case_name: str = "unit_test",
) -> dict:
    flights_df = pd.DataFrame(flights_rows)
    flights_df["scheduled_departure_utc"] = pd.to_datetime(flights_df["scheduled_departure_utc"], utc=True)
    flights_df["scheduled_arrival_utc"] = pd.to_datetime(flights_df["scheduled_arrival_utc"], utc=True)
    aircraft_df = pd.DataFrame(aircraft_rows)

    inputs = types.SimpleNamespace(
        flights=flights_df,
        aircraft=aircraft_df,
        scenario_weights={name: 1.0 / len(scenario_names) for name in scenario_names},
    )
    variables = {"d": {k: FakeVar(v) for k, v in d_values.items()}}
    return {"case": case_name, "inputs": inputs, "variables": variables}


def test_validate_legs_turnaround_formula_no_delay():
    """With zero delay on both flights, available_turnaround must equal the
    raw scheduled gap exactly."""
    case_result = _make_fake_case_result(
        flights_rows=[
            {"flight_id": "F1", "origin": "AAA", "destination": "BBB",
             "scheduled_departure_utc": "2026-01-01 08:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 09:00:00+00:00"},
            {"flight_id": "F2", "origin": "BBB", "destination": "CCC",
             "scheduled_departure_utc": "2026-01-01 10:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 11:00:00+00:00"},
        ],
        aircraft_rows=[{"aircraft_id": "AC1", "min_turnaround_min": 45}],
        d_values={("F1", "nominal"): 0.0, ("F2", "nominal"): 0.0},
        scenario_names=["nominal"],
    )
    rotations = {"AC1": {"chain": ["F1", "F2"], "complete": True, "expected_length": 2, "note": ""}}
    legs_df = var.validate_legs(case_result, rotations)

    row = legs_df.iloc[0]
    assert row["scheduled_turnaround_min"] == 60.0
    assert row["available_turnaround_min"] == 60.0
    assert row["turnaround_ok"] == True  # noqa: E712
    assert row["connectivity_ok"] == True  # noqa: E712
    assert row["leg_status"] == "OK"


def test_validate_legs_turnaround_formula_with_delays_no_double_counting():
    """Preceding flight arrives 20 min late, following flight departs 10 min
    late: available turnaround must shrink by exactly (20 - 10) = 10
    minutes relative to the scheduled gap -- not by 20, not by 30."""
    case_result = _make_fake_case_result(
        flights_rows=[
            {"flight_id": "F1", "origin": "AAA", "destination": "BBB",
             "scheduled_departure_utc": "2026-01-01 08:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 09:00:00+00:00"},
            {"flight_id": "F2", "origin": "BBB", "destination": "CCC",
             "scheduled_departure_utc": "2026-01-01 10:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 11:00:00+00:00"},
        ],
        aircraft_rows=[{"aircraft_id": "AC1", "min_turnaround_min": 45}],
        d_values={("F1", "nominal"): 20.0, ("F2", "nominal"): 10.0},
        scenario_names=["nominal"],
    )
    rotations = {"AC1": {"chain": ["F1", "F2"], "complete": True, "expected_length": 2, "note": ""}}
    legs_df = var.validate_legs(case_result, rotations)

    row = legs_df.iloc[0]
    assert row["scheduled_turnaround_min"] == 60.0
    assert row["available_turnaround_min"] == 50.0  # 60 + (10 - 20)
    assert row["turnaround_ok"] == True  # noqa: E712 -- 50 >= 45


def test_validate_legs_detects_turnaround_violation_below_minimum():
    """Engineered case: preceding flight's delay eats into the gap enough
    to breach the 45-minute requirement. This can't happen with real MILP
    output (C8 forbids it for any z=1 arc), so it must be constructed by
    hand to confirm the detector actually fires."""
    case_result = _make_fake_case_result(
        flights_rows=[
            {"flight_id": "F1", "origin": "AAA", "destination": "BBB",
             "scheduled_departure_utc": "2026-01-01 08:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 09:00:00+00:00"},
            {"flight_id": "F2", "origin": "BBB", "destination": "CCC",
             "scheduled_departure_utc": "2026-01-01 09:50:00+00:00",  # 50-min scheduled gap
             "scheduled_arrival_utc": "2026-01-01 11:00:00+00:00"},
        ],
        aircraft_rows=[{"aircraft_id": "AC1", "min_turnaround_min": 45}],
        d_values={("F1", "nominal"): 30.0, ("F2", "nominal"): 0.0},
        scenario_names=["nominal"],
    )
    rotations = {"AC1": {"chain": ["F1", "F2"], "complete": True, "expected_length": 2, "note": ""}}
    legs_df = var.validate_legs(case_result, rotations)

    row = legs_df.iloc[0]
    assert row["scheduled_turnaround_min"] == 50.0
    assert row["available_turnaround_min"] == 20.0  # 50 + (0 - 30)
    assert row["turnaround_ok"] == False  # noqa: E712 -- 20 < 45
    assert row["leg_status"] == "VIOLATION"


def test_validate_legs_detects_connectivity_violation():
    case_result = _make_fake_case_result(
        flights_rows=[
            {"flight_id": "F1", "origin": "AAA", "destination": "BBB",
             "scheduled_departure_utc": "2026-01-01 08:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 09:00:00+00:00"},
            {"flight_id": "F2", "origin": "ZZZ", "destination": "CCC",  # does NOT match F1's destination
             "scheduled_departure_utc": "2026-01-01 10:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 11:00:00+00:00"},
        ],
        aircraft_rows=[{"aircraft_id": "AC1", "min_turnaround_min": 45}],
        d_values={("F1", "nominal"): 0.0, ("F2", "nominal"): 0.0},
        scenario_names=["nominal"],
    )
    rotations = {"AC1": {"chain": ["F1", "F2"], "complete": True, "expected_length": 2, "note": ""}}
    legs_df = var.validate_legs(case_result, rotations)

    row = legs_df.iloc[0]
    assert row["connectivity_ok"] == False  # noqa: E712
    assert row["leg_status"] == "VIOLATION"


def test_validate_legs_missing_information_row_for_incomplete_chain():
    case_result = _make_fake_case_result(
        flights_rows=[
            {"flight_id": "F1", "origin": "AAA", "destination": "BBB",
             "scheduled_departure_utc": "2026-01-01 08:00:00+00:00",
             "scheduled_arrival_utc": "2026-01-01 09:00:00+00:00"},
        ],
        aircraft_rows=[{"aircraft_id": "AC1", "min_turnaround_min": 45}],
        d_values={},
        scenario_names=["nominal"],
    )
    rotations = {"AC1": {"chain": [], "complete": False, "expected_length": 2, "note": "MISSING INFORMATION: test"}}
    legs_df = var.validate_legs(case_result, rotations)

    assert len(legs_df) == 1
    assert legs_df.iloc[0]["leg_status"] == "MISSING_INFORMATION"
    assert legs_df.iloc[0]["turnaround_ok"] is None


# ---------------------------------------------------------------------------
# Integration tests: actually re-solve via the unmodified MILP pipeline
# ---------------------------------------------------------------------------

def _flights_csv_hash() -> str:
    return hashlib.sha256(var.FLIGHTS_PATH.read_bytes()).hexdigest()


def test_severe_case_rotation_matches_reported_cancellations_and_swap():
    before_hash = _flights_csv_hash()

    case_result = var.solve_case("severe", 240)
    rotations = var.reconstruct_rotation_chains(case_result["variables"])

    assert case_result["summary"]["solver_status"] == "Optimal"

    cancelled = set(
        case_result["summary"]["recovery_plan"]
        .loc[lambda df: df["cancelled"], "flight_id"]
    )
    assert cancelled == {"F001", "F002", "F009", "F010"}

    assert rotations["AC001"]["complete"] is True
    assert rotations["AC001"]["chain"] == ["F011", "F012"]
    assert rotations["AC003"]["complete"] is True
    assert rotations["AC003"]["chain"] == ["F003", "F004"]
    assert rotations["AC002"]["chain"] == ["F005", "F006", "F007", "F008"]
    assert rotations["AC004"]["chain"] == ["F013", "F014", "F015", "F016"]

    # Cancelled flights must never appear in any operated rotation.
    all_chained = {f for rot in rotations.values() for f in rot["chain"]}
    assert all_chained.isdisjoint(cancelled)

    legs_df = var.validate_legs(case_result, rotations)
    assert (legs_df["leg_status"] == "VIOLATION").sum() == 0
    assert (legs_df["leg_status"] == "MISSING_INFORMATION").sum() == 0

    flight_checks_df = var.validate_flights(case_result, rotations)
    assert (flight_checks_df["single_assignment_ok"] == False).sum() == 0  # noqa: E712
    assert (flight_checks_df["type_compatibility_ok"] == False).sum() == 0  # noqa: E712
    assert (flight_checks_df["home_base_ok"] == False).sum() == 0  # noqa: E712

    assert _flights_csv_hash() == before_hash  # original CSV untouched


@pytest.mark.parametrize("case_name,f001_delay", var.CASES)
def test_all_cases_produce_zero_violations_and_zero_missing_information(case_name, f001_delay):
    case_result = var.solve_case(case_name, f001_delay)
    rotations = var.reconstruct_rotation_chains(case_result["variables"])
    legs_df = var.validate_legs(case_result, rotations)
    flight_checks_df = var.validate_flights(case_result, rotations)

    assert (legs_df["leg_status"] == "VIOLATION").sum() == 0
    assert (legs_df["leg_status"] == "MISSING_INFORMATION").sum() == 0
    assert (flight_checks_df["single_assignment_ok"] == False).sum() == 0  # noqa: E712
    bad_type = flight_checks_df["type_compatibility_ok"]
    assert ((bad_type == False) & bad_type.notna()).sum() == 0  # noqa: E712
    bad_home = flight_checks_df["home_base_ok"]
    assert ((bad_home == False) & bad_home.notna()).sum() == 0  # noqa: E712


def test_flights_csv_unchanged_after_full_run():
    before_hash = _flights_csv_hash()
    for case_name, f001_delay in var.CASES:
        var.solve_case(case_name, f001_delay)
    assert _flights_csv_hash() == before_hash
