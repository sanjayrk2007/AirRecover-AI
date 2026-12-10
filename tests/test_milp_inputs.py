"""Tests for the MILP v1.0 Milestone 1 input preparation and validation
layer (src/optimization/milp_inputs.py).

These exercise the approved Milestone 1 decisions directly: type-based
aircraft compatibility, midnight-UTC + 30-min prep initial availability,
a soft L_i=60min threshold, and the approved illustrative USD cost
structure (cancellation >> excess-delay penalty > ordinary delay cost).

b_i_omega tests call the EXISTING scenario_framework.build_network_scenarios
directly (no reimplementation), confirming milp_inputs.py only reuses it.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.optimization import milp_inputs
from src.optimization.milp_inputs import (
    PROBABILITY_SUM_TOLERANCE,
    MilpInputError,
    assemble_milp_inputs,
    build_compatibility_matrix,
    build_initial_location_indicator,
    compute_initial_availability_big_m,
    compute_objective_delay_upper_bounds,
    compute_objective_upper_bound,
    compute_turnaround_big_m,
    extract_b_i_omega,
    load_aircraft,
    load_flights,
    load_milp_aircraft_params,
    load_milp_flight_params,
    load_milp_model_params,
    scenario_weights,
    validate_aircraft_params,
    validate_and_filter_scenarios,
    validate_compatibility_matrix,
    validate_flight_params,
    validate_initial_location_consistency,
    validate_model_params,
    validate_no_missing_values,
    validate_operating_date,
    validate_penalty_ordering,
    validate_utc_timestamps,
)
from src.optimization.scenario_framework import ScenarioSpec, build_network_scenarios

EXPECTED_FLIGHT_COUNT = 16
EXPECTED_AIRCRAFT_COUNT = 4


@pytest.fixture(scope="module")
def flights():
    return load_flights()


@pytest.fixture(scope="module")
def aircraft():
    return load_aircraft()


@pytest.fixture(scope="module")
def flight_params():
    return load_milp_flight_params()


@pytest.fixture(scope="module")
def aircraft_params():
    return load_milp_aircraft_params()


@pytest.fixture(scope="module")
def model_params():
    return load_milp_model_params()


@pytest.fixture(scope="module")
def ml_predictions(flights):
    return pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.3,
        "cancellation_probability": 0.02,
    })


# ============================================================
# Operating date / timestamp validation
# ============================================================

def test_operating_date_is_verified_single_day(flights):
    validate_operating_date(flights)  # must not raise


def test_operating_date_rejects_mixed_dates(flights):
    bad = flights.copy()
    bad.loc[0, "scheduled_departure_utc"] = pd.Timestamp("2026-06-16 08:00", tz="UTC")
    with pytest.raises(MilpInputError, match="operating date"):
        validate_operating_date(bad)


def test_utc_timestamps_accepted(flights):
    validate_utc_timestamps(flights, ["scheduled_departure_utc", "scheduled_arrival_utc"])


def test_utc_timestamps_rejects_naive_datetime(flights):
    bad = flights.copy()
    bad["scheduled_departure_utc"] = bad["scheduled_departure_utc"].dt.tz_localize(None)
    with pytest.raises(MilpInputError, match="timezone-naive"):
        validate_utc_timestamps(bad, ["scheduled_departure_utc"])


def test_utc_timestamps_rejects_non_utc_timezone(flights):
    import datetime

    bad = flights.copy()
    fixed_offset = datetime.timezone(datetime.timedelta(hours=-5))
    bad["scheduled_departure_utc"] = bad["scheduled_departure_utc"].dt.tz_convert(fixed_offset)
    with pytest.raises(MilpInputError, match="not in UTC"):
        validate_utc_timestamps(bad, ["scheduled_departure_utc"])


# ============================================================
# Missing-value validation
# ============================================================

def test_no_missing_values_passes_on_clean_data(flight_params):
    validate_no_missing_values(
        flight_params,
        ["flight_id", "required_aircraft_type", "max_permitted_delay_min"],
        "milp_flight_params.csv",
    )


def test_no_missing_values_detects_nan(flight_params):
    bad = flight_params.copy()
    bad.loc[0, "max_permitted_delay_min"] = None
    with pytest.raises(MilpInputError, match="missing values"):
        validate_no_missing_values(bad, ["flight_id", "max_permitted_delay_min"], "test")


def test_no_missing_values_detects_missing_column(flight_params):
    bad = flight_params.drop(columns=["max_permitted_delay_min"])
    with pytest.raises(MilpInputError, match="missing required columns"):
        validate_no_missing_values(bad, ["flight_id", "max_permitted_delay_min"], "test")


# ============================================================
# Aircraft params validation (O_k, R_ik^start)
# ============================================================

def test_aircraft_params_valid(aircraft, aircraft_params):
    validate_aircraft_params(aircraft, aircraft_params)  # must not raise


def test_aircraft_params_covers_every_aircraft_exactly(aircraft, aircraft_params):
    assert set(aircraft_params["aircraft_id"]) == set(aircraft["aircraft_id"])
    assert len(aircraft_params) == EXPECTED_AIRCRAFT_COUNT


def test_aircraft_params_rejects_negative_prep_time(aircraft, aircraft_params):
    bad = aircraft_params.copy()
    bad.loc[0, "prep_time_min"] = -5
    with pytest.raises(MilpInputError, match="prep_time_min"):
        validate_aircraft_params(aircraft, bad)


def test_aircraft_params_rejects_aircraft_id_mismatch(aircraft, aircraft_params):
    bad = aircraft_params.copy()
    bad.loc[0, "aircraft_id"] = "AC999"
    with pytest.raises(MilpInputError, match="aircraft_id mismatch"):
        validate_aircraft_params(aircraft, bad)


def test_initial_availability_is_midnight_utc_with_30min_prep(aircraft_params):
    assert (aircraft_params["initial_availability_utc"] == pd.Timestamp("2026-06-15 00:00", tz="UTC")).all()
    assert (aircraft_params["prep_time_min"] == 30).all()


# ============================================================
# Flight params validation (L_i, costs)
# ============================================================

def test_flight_params_valid(flights, flight_params, aircraft):
    validate_flight_params(flights, flight_params, aircraft)  # must not raise


def test_flight_params_covers_every_flight_exactly(flights, flight_params):
    assert set(flight_params["flight_id"]) == set(flights["flight_id"])
    assert len(flight_params) == EXPECTED_FLIGHT_COUNT


def test_soft_delay_threshold_is_60_for_every_flight(flight_params):
    assert (flight_params["max_permitted_delay_min"] == 60).all()


def test_flight_params_rejects_unknown_aircraft_type(flights, flight_params, aircraft):
    bad = flight_params.copy()
    bad.loc[0, "required_aircraft_type"] = "A380"
    with pytest.raises(MilpInputError, match="unknown aircraft types"):
        validate_flight_params(flights, bad, aircraft)


def test_flight_params_rejects_non_positive_delay_threshold(flights, flight_params, aircraft):
    bad = flight_params.copy()
    bad.loc[0, "max_permitted_delay_min"] = 0
    with pytest.raises(MilpInputError, match="max_permitted_delay_min"):
        validate_flight_params(flights, bad, aircraft)


def test_flight_params_rejects_non_positive_cancellation_cost(flights, flight_params, aircraft):
    bad = flight_params.copy()
    bad.loc[0, "cancellation_cost_usd"] = -1
    with pytest.raises(MilpInputError, match="cancellation_cost_usd"):
        validate_flight_params(flights, bad, aircraft)


def test_flight_params_rejects_non_positive_delay_cost(flights, flight_params, aircraft):
    bad = flight_params.copy()
    bad.loc[0, "delay_cost_per_min_usd"] = 0
    with pytest.raises(MilpInputError, match="delay_cost_per_min_usd"):
        validate_flight_params(flights, bad, aircraft)


# ============================================================
# Model params validation (currency, excess-delay penalty)
# ============================================================

def test_model_params_valid(model_params):
    validate_model_params(model_params)  # must not raise


def test_model_params_currency_is_usd(model_params):
    assert model_params["currency"] == "USD"


def test_model_params_rejects_non_usd_currency(model_params):
    bad = dict(model_params)
    bad["currency"] = "INR"
    with pytest.raises(MilpInputError, match="USD"):
        validate_model_params(bad)


def test_model_params_rejects_non_positive_penalty(model_params):
    bad = dict(model_params)
    bad["excess_delay_penalty_per_min_usd"] = 0
    with pytest.raises(MilpInputError, match="excess_delay_penalty_per_min_usd"):
        validate_model_params(bad)


def test_excess_delay_penalty_is_six_dollars_per_min(model_params):
    assert model_params["excess_delay_penalty_per_min_usd"] == 6.00


# ============================================================
# Approved relative penalty structure:
# cancellation >> excess-delay penalty > ordinary delay cost
# ============================================================

def test_penalty_ordering_holds_for_approved_values(flight_params, model_params):
    validate_penalty_ordering(flight_params, model_params)  # must not raise


def test_penalty_ordering_rejects_penalty_below_ordinary_delay_cost(flight_params, model_params):
    bad = dict(model_params)
    bad["excess_delay_penalty_per_min_usd"] = 1.0  # below delay_cost_per_min_usd=1.20
    with pytest.raises(MilpInputError, match="must exceed delay_cost_per_min_usd"):
        validate_penalty_ordering(flight_params, bad)


def test_penalty_ordering_does_not_compare_cancellation_to_penalty_rate(flight_params, model_params):
    """cancellation_cost_usd ($/flight) and excess_delay_penalty_per_min_usd
    ($/minute) are different units; comparing them directly would be
    dimensionally inconsistent, so this must NOT raise even when the
    cancellation figure is numerically smaller than the per-minute rate."""
    bad_flight_params = flight_params.copy()
    bad_flight_params["cancellation_cost_usd"] = 5.0  # below the $6.00/min penalty rate, but different units
    validate_penalty_ordering(bad_flight_params, model_params)  # must NOT raise


# ============================================================
# Compatibility matrix A_ik (type-based, approved decision #1)
# ============================================================

def test_compatibility_matrix_is_binary_and_complete(flights, aircraft, flight_params):
    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    validate_compatibility_matrix(A_ik, flights, aircraft)
    assert A_ik.isin([0, 1]).all().all()
    assert set(A_ik.index) == set(flights["flight_id"])
    assert set(A_ik.columns) == set(aircraft["aircraft_id"])


def test_compatibility_matches_type_equality(flights, aircraft, flight_params):
    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    type_by_aircraft = aircraft.set_index("aircraft_id")["aircraft_type"]
    type_by_flight = flight_params.set_index("flight_id")["required_aircraft_type"]
    for fid in flights["flight_id"]:
        for ac_id in aircraft["aircraft_id"]:
            expected = int(type_by_aircraft[ac_id] == type_by_flight[fid])
            assert A_ik.loc[fid, ac_id] == expected


def test_each_flight_compatible_with_exactly_two_aircraft(flights, aircraft, flight_params):
    # Given 2 aircraft of each type (A320 x2, B737 x2) in the current network.
    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    assert (A_ik.sum(axis=1) == 2).all()


def test_required_aircraft_type_derived_from_original_assignment(flights, aircraft, flight_params):
    """Direct check (issue 3): required_aircraft_type in milp_flight_params.csv
    must equal the aircraft_type of each flight's ORIGINALLY assigned
    aircraft in flights.csv -- not an independently chosen label."""
    type_by_aircraft = aircraft.set_index("aircraft_id")["aircraft_type"]
    original_assignment = flights.set_index("flight_id")["aircraft_id"]
    required_type = flight_params.set_index("flight_id")["required_aircraft_type"]
    for fid in flights["flight_id"]:
        expected_type = type_by_aircraft[original_assignment[fid]]
        assert required_type[fid] == expected_type, (
            f"{fid}: required_aircraft_type={required_type[fid]!r} does not match "
            f"originally-assigned aircraft's type {expected_type!r}"
        )


def test_originally_assigned_aircraft_remains_compatible(flights, aircraft, flight_params):
    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    original = flights.set_index("flight_id")["aircraft_id"]
    for fid, ac_id in original.items():
        assert A_ik.loc[fid, ac_id] == 1


def test_compatibility_validation_rejects_flight_with_no_compatible_aircraft(flights, aircraft, flight_params):
    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    A_ik.iloc[0, :] = 0
    with pytest.raises(MilpInputError, match="zero compatible aircraft"):
        validate_compatibility_matrix(A_ik, flights, aircraft)


def test_compatibility_validation_rejects_non_binary_values(flights, aircraft, flight_params):
    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    A_ik.iloc[0, 0] = 2
    with pytest.raises(MilpInputError, match="binary"):
        validate_compatibility_matrix(A_ik, flights, aircraft)


# ============================================================
# Initial location P_k / g_ik
# ============================================================

def test_initial_location_consistency_holds_for_current_network(aircraft, flights):
    validate_initial_location_consistency(aircraft, flights)  # must not raise


def test_initial_location_consistency_detects_mismatch(aircraft, flights):
    bad_aircraft = aircraft.copy()
    bad_aircraft.loc[0, "home_base"] = "LAX"
    with pytest.raises(MilpInputError, match="home_base"):
        validate_initial_location_consistency(bad_aircraft, flights)


def test_g_ik_matches_home_base_equality(flights, aircraft):
    g = build_initial_location_indicator(flights, aircraft)
    home_base = aircraft.set_index("aircraft_id")["home_base"]
    for fid, origin in zip(flights["flight_id"], flights["origin"]):
        for ac_id in aircraft["aircraft_id"]:
            assert g.loc[fid, ac_id] == int(origin == home_base[ac_id])


def test_each_aircraft_has_at_least_one_valid_first_flight(flights, aircraft):
    g = build_initial_location_indicator(flights, aircraft)
    assert (g.sum(axis=0) >= 1).all()


# ============================================================
# Objective-derived delay upper bounds D_iw_max & Scenario-specific Big-M
# ============================================================

def test_no_midnight_planning_horizon_or_delay_cap():
    assert not hasattr(milp_inputs, "compute_planning_horizon")
    assert not hasattr(milp_inputs, "compute_delay_upper_bound")
    assert not hasattr(milp_inputs, "validate_delay_upper_bound")


def test_dynamic_objective_upper_bound_u(flight_params):
    u = compute_objective_upper_bound(flight_params)
    assert u == pytest.approx(16 * 600.0)
    assert u == pytest.approx(9600.0)

    modified = flight_params.copy()
    modified.loc[0, "cancellation_cost_usd"] = 1000.0
    assert compute_objective_upper_bound(modified) == pytest.approx(15 * 600.0 + 1000.0)


def test_objective_upper_bound_rejects_non_positive_cancellation_cost(flight_params):
    bad = flight_params.copy()
    bad.loc[0, "cancellation_cost_usd"] = 0.0
    with pytest.raises(MilpInputError, match="cancellation_cost_usd"):
        compute_objective_upper_bound(bad)


def test_objective_delay_upper_bounds_formula_and_scenario_specificity(flights, flight_params, ml_predictions):
    scenarios = validate_and_filter_scenarios(build_network_scenarios(flights, ml_predictions))
    u = compute_objective_upper_bound(flight_params)
    d_max = compute_objective_delay_upper_bounds(flight_params, scenarios, objective_upper_bound_usd=u)

    assert set(d_max.index) == set(flights["flight_id"])
    assert list(d_max.columns) == [s.name for s in scenarios]

    c_delay = flight_params.set_index("flight_id")["delay_cost_per_min_usd"]
    for sc in scenarios:
        expected = u / (sc.weight * c_delay)
        pd.testing.assert_series_equal(d_max[sc.name], expected, check_names=False)

    # Different scenario weights produce distinct scenario-specific bounds
    assert d_max.nunique(axis=1).eq(len(scenarios)).all()


def test_objective_delay_upper_bounds_vary_with_flight_delay_cost(flights, flight_params):
    sc1 = ScenarioSpec(name="s1", weight=0.25, flights=flights.copy())
    sc2 = ScenarioSpec(name="s2", weight=0.75, flights=flights.copy())
    modified = flight_params.copy()
    modified.loc[0, "delay_cost_per_min_usd"] = 2.40  # double the 1.20 rate
    d_max = compute_objective_delay_upper_bounds(modified, [sc1, sc2])

    f0 = modified.loc[0, "flight_id"]
    f1 = modified.loc[1, "flight_id"]
    assert d_max.loc[f0, "s1"] == pytest.approx(0.5 * d_max.loc[f1, "s1"])
    assert d_max.loc[f0, "s2"] == pytest.approx(d_max.loc[f0, "s1"] / 3.0)


def test_objective_delay_upper_bounds_rejects_non_positive_delay_cost(flights, flight_params):
    sc = ScenarioSpec(name="s1", weight=1.0, flights=flights.copy())
    bad = flight_params.copy()
    bad.loc[0, "delay_cost_per_min_usd"] = 0.0
    with pytest.raises(MilpInputError, match="delay_cost_per_min_usd"):
        compute_objective_delay_upper_bounds(bad, [sc])

    bad.loc[0, "delay_cost_per_min_usd"] = -1.2
    with pytest.raises(MilpInputError, match="delay_cost_per_min_usd"):
        compute_objective_delay_upper_bounds(bad, [sc])


def test_soft_threshold_preserved_and_not_capped_at_60(flights, flight_params, ml_predictions):
    inputs = assemble_milp_inputs(ml_predictions)
    L_i = inputs.flight_params.set_index("flight_id")["max_permitted_delay_min"]
    assert (L_i == 60).all()
    # Objective-derived bounds are strictly larger than L_i=60min and do not cap d_iw at 60
    assert (inputs.delay_upper_bound_min.to_numpy() > 60.0).all()
    # Late-day flights are not capped at midnight either (e.g. > 315 min)
    assert inputs.delay_upper_bound_min.min().min() > 1000.0


def test_scenario_validation_rejects_negative_probability(flights):
    scenarios = [
        ScenarioSpec(name="neg", weight=-0.1, flights=flights.copy()),
        ScenarioSpec(name="pos", weight=1.1, flights=flights.copy()),
    ]
    with pytest.raises(MilpInputError, match="negative probability"):
        validate_and_filter_scenarios(scenarios)


def test_scenario_validation_excludes_zero_probability_without_renormalizing(flights, flight_params):
    scenarios = [
        ScenarioSpec(name="zero_sc", weight=0.0, flights=flights.copy()),
        ScenarioSpec(name="pos_a", weight=0.4, flights=flights.copy()),
        ScenarioSpec(name="pos_b", weight=0.6, flights=flights.copy()),
    ]
    retained = validate_and_filter_scenarios(scenarios)
    assert [s.name for s in retained] == ["pos_a", "pos_b"]
    assert [s.weight for s in retained] == pytest.approx([0.4, 0.6])

    d_max = compute_objective_delay_upper_bounds(flight_params, retained)
    assert list(d_max.columns) == ["pos_a", "pos_b"]
    assert "zero_sc" not in d_max.columns


def test_scenario_validation_rejects_bad_probability_sum_without_renormalizing(flights):
    scenarios_low = [
        ScenarioSpec(name="a", weight=0.4, flights=flights.copy()),
        ScenarioSpec(name="b", weight=0.5, flights=flights.copy()),
    ]
    with pytest.raises(MilpInputError, match="sum to 1.0"):
        validate_and_filter_scenarios(scenarios_low)

    scenarios_high = [
        ScenarioSpec(name="a", weight=0.6, flights=flights.copy()),
        ScenarioSpec(name="b", weight=0.5, flights=flights.copy()),
    ]
    with pytest.raises(MilpInputError, match="sum to 1.0"):
        validate_and_filter_scenarios(scenarios_high)

    # Within tolerance is accepted without modifying weights
    within_tol = [
        ScenarioSpec(name="a", weight=0.4, flights=flights.copy()),
        ScenarioSpec(name="b", weight=0.6 + 0.5 * PROBABILITY_SUM_TOLERANCE, flights=flights.copy()),
    ]
    retained = validate_and_filter_scenarios(within_tol)
    assert retained[0].weight == 0.4
    assert retained[1].weight == 0.6 + 0.5 * PROBABILITY_SUM_TOLERANCE


def test_scenario_validation_rejects_empty_scenario_set(flights):
    with pytest.raises(MilpInputError, match="empty"):
        validate_and_filter_scenarios([])

    all_zero = [
        ScenarioSpec(name="z1", weight=0.0, flights=flights.copy()),
        ScenarioSpec(name="z2", weight=0.0, flights=flights.copy()),
    ]
    with pytest.raises(MilpInputError, match="strictly positive probability"):
        validate_and_filter_scenarios(all_zero)


def test_turnaround_big_m_is_scenario_specific():
    # M_ijkw = max(0, D_iw_max + S_i^arr + R_ijk - S_j^dep)
    m_w1 = compute_turnaround_big_m(s_i_arr_min=600, s_j_dep_min=650, r_ijk_min=45, d_max_iw_min=16000.0)
    m_w2 = compute_turnaround_big_m(s_i_arr_min=600, s_j_dep_min=650, r_ijk_min=45, d_max_iw_min=80000.0)
    assert m_w1 == pytest.approx(15995.0)
    assert m_w2 == pytest.approx(79995.0)
    assert m_w1 != m_w2


def test_turnaround_big_m_floors_at_zero():
    m = compute_turnaround_big_m(s_i_arr_min=100, s_j_dep_min=10_000, r_ijk_min=0, d_max_iw_min=1.0)
    assert m == 0.0


def test_turnaround_big_m_mathematically_deactivates_c8_when_z_is_zero():
    """Mathematically verify C8:
        d_jw >= d_iw + S_i^arr + R_ijk - S_j^dep - M_ijkw * (1 - z_ijk)
    When z_ijk = 0, this must hold for EVERY d_iw in [0, D_iw_max] and d_jw >= 0
    (including the tightest case d_iw = D_iw_max, d_jw = 0).
    When z_ijk = 1, M_ijkw * (1 - z_ijk) = 0 so the exact turnaround constraint holds."""
    cases = [
        # (s_i_arr, s_j_dep, r_ijk, d_max_iw) -> positive M_ijkw
        (600.0, 650.0, 45.0, 16000.0),
        # large scheduled gap where M_ijkw floors at 0
        (100.0, 5000.0, 30.0, 1000.0),
    ]
    for s_i_arr, s_j_dep, r_ijk, d_max_iw in cases:
        m_ijkw = compute_turnaround_big_m(s_i_arr, s_j_dep, r_ijk, d_max_iw)
        for d_iw in (0.0, 0.5 * d_max_iw, d_max_iw):
            for d_jw in (0.0, 100.0):
                # z_ijk = 0: constraint must be deactivated (automatically satisfied)
                rhs_z0 = d_iw + s_i_arr + r_ijk - s_j_dep - m_ijkw * (1 - 0)
                assert d_jw >= rhs_z0 - 1e-9

        # z_ijk = 1: M_ijkw term vanishes; exact turnaround inequality applies
        d_iw_active = 120.0
        rhs_z1 = d_iw_active + s_i_arr + r_ijk - s_j_dep - m_ijkw * (1 - 1)
        assert rhs_z1 == pytest.approx(d_iw_active + s_i_arr + r_ijk - s_j_dep)


def test_initial_availability_big_m_unaffected_by_objective_delay_bound():
    # Derivation only depends on d_i_omega's lower bound (0), never its
    # upper bound, so D_iw_max / L_i play no role here.
    m = compute_initial_availability_big_m(o_k_min=0, r_ik_start_min=30, s_i_dep_min=480)
    assert m == max(0.0, 0 + 30 - 480)
    assert m == 0.0

    m2 = compute_initial_availability_big_m(o_k_min=600, r_ik_start_min=30, s_i_dep_min=480)
    assert m2 == 150.0


# ============================================================
# b_i_omega -- reused from scenario_framework, not duplicated
# ============================================================

def test_b_i_omega_has_six_named_scenarios(flights, ml_predictions):
    scenarios = build_network_scenarios(flights, ml_predictions)
    b = extract_b_i_omega(scenarios)
    assert set(b.columns) == {
        "nominal", "delay_p50", "delay_p75", "delay_p90", "delay_tail", "cancellation_stress",
    }


def test_b_i_omega_covers_every_flight(flights, ml_predictions):
    scenarios = build_network_scenarios(flights, ml_predictions)
    b = extract_b_i_omega(scenarios)
    assert set(b.index) == set(flights["flight_id"])


def test_b_i_omega_nominal_matches_original_initial_delay(flights, ml_predictions):
    scenarios = build_network_scenarios(flights, ml_predictions)
    b = extract_b_i_omega(scenarios)
    original = flights.set_index("flight_id")["initial_delay_minutes"]
    pd.testing.assert_series_equal(
        b["nominal"].sort_index(), original.sort_index(), check_names=False
    )


def test_scenario_weights_sum_to_one(flights, ml_predictions):
    scenarios = build_network_scenarios(flights, ml_predictions)
    weights = scenario_weights(scenarios)
    assert abs(sum(weights.values()) - 1.0) < 1e-6


# ============================================================
# End-to-end assembly
# ============================================================

def test_assemble_milp_inputs_runs_end_to_end(ml_predictions):
    inputs = assemble_milp_inputs(ml_predictions)
    assert len(inputs.flights) == EXPECTED_FLIGHT_COUNT
    assert len(inputs.aircraft) == EXPECTED_AIRCRAFT_COUNT
    assert inputs.compatibility_matrix.shape == (EXPECTED_FLIGHT_COUNT, EXPECTED_AIRCRAFT_COUNT)
    assert inputs.initial_location_indicator.shape == (EXPECTED_FLIGHT_COUNT, EXPECTED_AIRCRAFT_COUNT)
    assert abs(sum(inputs.scenario_weights.values()) - 1.0) < 1e-6
    assert inputs.model_params["currency"] == "USD"
    assert not hasattr(inputs, "planning_horizon_utc")
    assert inputs.objective_upper_bound_usd == pytest.approx(9600.0)
    assert inputs.delay_upper_bound_min.shape == (EXPECTED_FLIGHT_COUNT, len(inputs.scenario_weights))
    assert (inputs.delay_upper_bound_min.to_numpy() > 0).all()


def test_assemble_milp_inputs_does_not_mutate_original_csvs_on_disk():
    import hashlib

    from src.optimization.milp_inputs import AIRCRAFT_PATH, FLIGHTS_PATH

    def file_hash(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    before_flights, before_aircraft = file_hash(FLIGHTS_PATH), file_hash(AIRCRAFT_PATH)
    ml_predictions = pd.DataFrame({
        "flight_id": load_flights()["flight_id"], "delay_probability": 0.3, "cancellation_probability": 0.02,
    })
    assemble_milp_inputs(ml_predictions)
    after_flights, after_aircraft = file_hash(FLIGHTS_PATH), file_hash(AIRCRAFT_PATH)
    assert before_flights == after_flights
    assert before_aircraft == after_aircraft


# ---- assemble_milp_inputs_from_data (explicit inputs, no loader patching) ----

def _explicit_data():
    return dict(
        flights=milp_inputs.load_flights(),
        aircraft=milp_inputs.load_aircraft(),
        flight_params=milp_inputs.load_milp_flight_params(),
        aircraft_params=milp_inputs.load_milp_aircraft_params(),
        model_params=milp_inputs.load_milp_model_params(),
    )


def _preds():
    f = milp_inputs.load_flights()
    return pd.DataFrame({"flight_id": f["flight_id"], "delay_probability": 0.3, "cancellation_probability": 0.02})


def test_from_data_matches_assemble_milp_inputs():
    a = assemble_milp_inputs(_preds())
    b = milp_inputs.assemble_milp_inputs_from_data(_preds(), **_explicit_data())
    assert a.objective_upper_bound_usd == b.objective_upper_bound_usd
    assert a.scenario_weights == b.scenario_weights
    pd.testing.assert_frame_equal(a.flight_params, b.flight_params)
    pd.testing.assert_frame_equal(a.compatibility_matrix, b.compatibility_matrix)
    pd.testing.assert_frame_equal(a.delay_upper_bound_min, b.delay_upper_bound_min)


def test_from_data_does_not_mutate_or_alias_caller_data():
    data = _explicit_data()
    data["flight_params"]["cancellation_cost_usd"] = 777.0
    snapshot = data["flight_params"].copy(deep=True)
    out = milp_inputs.assemble_milp_inputs_from_data(_preds(), **data)
    assert (out.flight_params["cancellation_cost_usd"] == 777.0).all()
    pd.testing.assert_frame_equal(data["flight_params"], snapshot)
    out.flight_params["cancellation_cost_usd"] = 1.0
    assert (data["flight_params"]["cancellation_cost_usd"] == 777.0).all()


def test_from_data_still_validates_inputs():
    data = _explicit_data()
    data["flight_params"]["cancellation_cost_usd"] = 0.0
    with pytest.raises(MilpInputError):
        milp_inputs.assemble_milp_inputs_from_data(_preds(), **data)
