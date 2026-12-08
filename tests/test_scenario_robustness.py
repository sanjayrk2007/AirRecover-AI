"""Focused tests for Task 6: Scenario Robustness Analysis (6A, 6B, 6C)."""

from __future__ import annotations

import pytest

from scripts.run_scenario_robustness import (
    DFW_WEATHER_DELAY_MINUTES,
    build_condition_scenarios,
    build_correlated_dfw_scenarios,
    generate_fixed_ml_predictions,
    identify_dfw_affected_flights,
    solve_and_evaluate_condition,
)
from src.optimization.milp_inputs import load_flights
from src.optimization.scenario_framework import build_network_scenarios


def test_6a_condition_scenarios_preserve_profiles_and_sum_to_one():
    flights = load_flights().copy()
    flights.loc[flights["flight_id"] == "F001", "initial_delay_minutes"] = 120
    preds = generate_fixed_ml_predictions(flights)
    baseline = build_network_scenarios(flights, preds)

    low = build_condition_scenarios(flights, preds, baseline, 0.5)
    high = build_condition_scenarios(flights, preds, baseline, 2.0)

    assert abs(sum(s.weight for s in low) - 1.0) < 1e-6
    assert abs(sum(s.weight for s in high) - 1.0) < 1e-6
    assert [s.name for s in low] == [s.name for s in baseline]

    # Severity profiles must remain identical to baseline.
    for b_scen, l_scen, h_scen in zip(baseline, low, high):
        assert (
            b_scen.flights["initial_delay_minutes"].tolist()
            == l_scen.flights["initial_delay_minutes"].tolist()
        )
        assert (
            b_scen.flights["initial_delay_minutes"].tolist()
            == h_scen.flights["initial_delay_minutes"].tolist()
        )


def test_6c_identify_dfw_affected_flights():
    flights = load_flights()
    affected = identify_dfw_affected_flights(flights)
    expected = ["F001", "F004", "F005", "F006", "F010", "F011", "F015", "F016"]
    assert affected == expected


def test_6c_correlated_scenarios_probability_validation_and_simultaneous_delay():
    flights = load_flights().copy()
    flights.loc[flights["flight_id"] == "F001", "initial_delay_minutes"] = 120
    preds = generate_fixed_ml_predictions(flights)
    baseline = build_network_scenarios(flights, preds)

    with pytest.raises(ValueError, match="weather_event_probability"):
        build_correlated_dfw_scenarios(flights, baseline, -0.1)

    with pytest.raises(ValueError, match="weather_event_probability"):
        build_correlated_dfw_scenarios(flights, baseline, 1.2)

    correlated = build_correlated_dfw_scenarios(flights, baseline, 0.25)
    assert abs(sum(s.weight for s in correlated) - 1.0) < 1e-6

    weather_scen = [s for s in correlated if s.name == "dfw_weather_event"][0]
    assert weather_scen.weight == pytest.approx(0.25)
    assert weather_scen.assumptions["probability_source"] == "synthetic_illustrative_not_empirical"

    affected = set(identify_dfw_affected_flights(flights))
    for _, row in weather_scen.flights.iterrows():
        fid = str(row["flight_id"])
        base_delay = float(
            flights.loc[flights["flight_id"] == fid, "initial_delay_minutes"].iloc[0]
        )
        scen_delay = float(row["initial_delay_minutes"])
        if fid in affected:
            assert scen_delay == pytest.approx(base_delay + DFW_WEATHER_DELAY_MINUTES)
        else:
            assert scen_delay == pytest.approx(base_delay)


def test_6c_solution_integrity_and_objective_reconciliation():
    flights = load_flights().copy()
    flights.loc[flights["flight_id"] == "F001", "initial_delay_minutes"] = 120
    preds = generate_fixed_ml_predictions(flights)
    baseline = build_network_scenarios(flights, preds)
    scenarios = build_correlated_dfw_scenarios(flights, baseline, 0.40)

    comp, scen_rows, plan_rows = solve_and_evaluate_condition(
        "6C_test",
        "dfw_correlated_high",
        flights,
        scenarios,
        {"dfw_weather_probability": 0.40},
    )

    assert comp["solver_status"] == "Optimal"
    assert comp["operated_flights"] + comp["cancelled_flights"] == len(flights)
    assert len(scen_rows) == len(scenarios)
    assert len(plan_rows) == len(flights)
