"""Tests for the probabilistic disruption-scenario framework
(src/optimization/scenario_framework.py) and the delay-severity
alternatives evaluation (src/ml/build_delay_severity_scenarios.py).

These use small, hand-built synthetic data -- not real BTS data and not
dependent on the gitignored processed-data pipeline -- so they run on a
fresh clone with no setup beyond `pip install -r requirements.txt`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.build_delay_severity_scenarios import (
    apply_bucket_table,
    build_bucket_edges,
    empirical_coverage,
    empirical_quantile_table,
    evaluate_candidate,
    level_key,
    pinball_loss,
)
from src.optimization.scenario_framework import (
    DELAY_BAND_MASS,
    FALLBACK_QUANTILE_TABLE,
    ScenarioSpec,
    build_network_scenarios,
    decompose_outcome_probabilities,
    load_quantile_table,
    lookup_delay_quantiles,
    scenario_summary_table,
    validate_scenario_weights,
)


# ============================================================
# decompose_outcome_probabilities
# ============================================================

def test_outcome_probabilities_sum_to_one():
    for delay_p, cancel_p in [(0.0, 0.0), (0.5, 0.1), (1.0, 0.95), (0.3, 0.0), (0.0, 0.5)]:
        probs = decompose_outcome_probabilities(delay_p, cancel_p)
        assert probs["p_on_time"] >= 0
        assert probs["p_delayed"] >= 0
        assert probs["p_cancelled"] >= 0
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)


def test_higher_delay_probability_increases_delayed_outcome():
    low = decompose_outcome_probabilities(0.1, 0.0)
    high = decompose_outcome_probabilities(0.8, 0.0)
    assert high["p_delayed"] > low["p_delayed"]
    assert high["p_on_time"] < low["p_on_time"]


def test_cancellation_probability_is_not_a_deterministic_trigger():
    """Cancellation probability must only ever shift a probability mass,
    never switch a flight into a hard 'cancelled' state on its own."""
    probs = decompose_outcome_probabilities(0.5, 0.9)
    # Even at a very high cancellation probability, this is a probability
    # weight, not a boolean -- p_cancelled is clipped below 1 and the other
    # branches remain non-zero.
    assert 0.0 < probs["p_cancelled"] < 1.0
    assert probs["p_on_time"] > 0.0
    assert probs["p_delayed"] > 0.0


# ============================================================
# Quantile table loading / lookup
# ============================================================

def test_fallback_quantile_table_is_clearly_labeled():
    missing_path = Path("/tmp/definitely_not_a_real_quantile_table_file.json")
    table = load_quantile_table(missing_path)
    assert table["is_fallback"] is True
    assert "FALLBACK_DEFAULT" in table["source"]


def test_quantile_lookup_is_monotonic_in_bucket():
    table = FALLBACK_QUANTILE_TABLE
    low = lookup_delay_quantiles(0.01, table)
    high = lookup_delay_quantiles(0.99, table)
    assert high["p50"] >= low["p50"]
    assert high["p90"] >= high["p75"] >= high["p50"]


# ============================================================
# build_network_scenarios
# ============================================================

def _toy_network():
    flights = pd.DataFrame([
        {"flight_id": "T1", "aircraft_id": "AC1", "origin": "DFW", "destination": "ORD",
         "scheduled_departure_utc": pd.Timestamp("2026-01-01 08:00", tz="UTC"),
         "scheduled_arrival_utc": pd.Timestamp("2026-01-01 10:00", tz="UTC"),
         "initial_delay_minutes": 0},
        {"flight_id": "T2", "aircraft_id": "AC1", "origin": "ORD", "destination": "DFW",
         "scheduled_departure_utc": pd.Timestamp("2026-01-01 11:30", tz="UTC"),
         "scheduled_arrival_utc": pd.Timestamp("2026-01-01 13:30", tz="UTC"),
         "initial_delay_minutes": 0},
    ])
    ml_predictions = pd.DataFrame([
        {"flight_id": "T1", "delay_probability": 0.8, "cancellation_probability": 0.2},
        {"flight_id": "T2", "delay_probability": 0.1, "cancellation_probability": 0.01},
    ])
    return flights, ml_predictions


def test_scenario_weights_sum_to_one():
    flights, ml_predictions = _toy_network()
    scenarios = build_network_scenarios(flights, ml_predictions)
    validate_scenario_weights(scenarios)  # must not raise
    assert sum(s.weight for s in scenarios) == pytest.approx(1.0, abs=1e-6)


def test_six_named_scenarios_present():
    flights, ml_predictions = _toy_network()
    scenarios = build_network_scenarios(flights, ml_predictions)
    names = {s.name for s in scenarios}
    assert names == {
        "nominal", "delay_p50", "delay_p75", "delay_p90", "delay_tail", "cancellation_stress",
    }


def test_validate_scenario_weights_rejects_bad_total():
    bogus = [
        ScenarioSpec(name="a", weight=0.3, flights=pd.DataFrame()),
        ScenarioSpec(name="b", weight=0.3, flights=pd.DataFrame()),
    ]
    with pytest.raises(ValueError, match="must sum to 1.0"):
        validate_scenario_weights(bogus)


def test_high_delay_probability_flight_gets_larger_delay_in_higher_quantile_scenarios():
    flights, ml_predictions = _toy_network()
    scenarios = build_network_scenarios(flights, ml_predictions)
    by_name = {s.name: s for s in scenarios}

    t1_p50 = by_name["delay_p50"].flights.set_index("flight_id").loc["T1", "initial_delay_minutes"]
    t1_p90 = by_name["delay_p90"].flights.set_index("flight_id").loc["T1", "initial_delay_minutes"]
    assert t1_p90 >= t1_p50 > 0

    # T2 has low delay_probability -- should see little to no bump.
    t2_nominal = by_name["nominal"].flights.set_index("flight_id").loc["T2", "initial_delay_minutes"]
    t2_p50 = by_name["delay_p50"].flights.set_index("flight_id").loc["T2", "initial_delay_minutes"]
    assert t2_p50 >= t2_nominal


def test_cancellation_scenario_only_affects_flights_above_threshold():
    flights, ml_predictions = _toy_network()
    scenarios = build_network_scenarios(flights, ml_predictions, cancellation_threshold=0.15)
    cancel_scenario = next(s for s in scenarios if s.name == "cancellation_stress")
    affected = cancel_scenario.assumptions["flights_realizing_cancellation"]
    assert affected == ["T1"]  # only T1 has cancellation_probability (0.2) >= 0.15


def test_scenario_summary_table_has_expected_columns():
    flights, ml_predictions = _toy_network()
    scenarios = build_network_scenarios(flights, ml_predictions)
    table = scenario_summary_table(scenarios)
    assert list(table.columns) == ["scenario", "weight", "flights_with_added_disruption", "basis"]
    assert table["weight"].sum() == pytest.approx(1.0, abs=1e-6)


def test_delay_band_mass_sums_to_one():
    assert sum(DELAY_BAND_MASS.values()) == pytest.approx(1.0)


# ============================================================
# Delay-severity alternatives evaluation (pure functions)
# ============================================================

def test_pinball_loss_zero_for_perfect_prediction():
    y = np.array([5.0, 10.0, 20.0, 0.0])
    assert pinball_loss(y, y, 0.5) == 0.0
    assert pinball_loss(y, y, 0.9) == 0.0


def test_pinball_loss_penalizes_underprediction_more_at_high_quantile():
    y_true = np.array([100.0])
    under = np.array([50.0])
    over = np.array([150.0])
    # At q=0.9, underprediction should be penalized more heavily than
    # overprediction of the same magnitude.
    assert pinball_loss(y_true, under, 0.9) > pinball_loss(y_true, over, 0.9)


def test_empirical_coverage_matches_known_fraction():
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    preds = np.full(10, 5.0)
    # 5 of 10 values are <= 5.0
    assert empirical_coverage(y, preds) == pytest.approx(0.5)


def test_bucket_quantile_table_out_of_sample_chronological_holdout():
    """Fit the empirical quantile table on an earlier chronological slice and
    verify out-of-sample coverage and sample counts per probability bucket on a
    later holdout slice (never evaluating on the same data used to fit)."""
    rng = np.random.default_rng(42)
    n_total = 4000
    probs = rng.uniform(0, 1, n_total)
    delay = np.maximum(0.0, 10 + 80 * probs + rng.normal(0, 15, n_total))

    # Chronological split: first 75% fit, final 25% holdout
    split = 3000
    fit_probs, holdout_probs = probs[:split], probs[split:]
    fit_delay, holdout_delay = delay[:split], delay[split:]

    edges = build_bucket_edges(fit_probs, n_buckets=5)
    table = empirical_quantile_table(fit_probs, fit_delay, edges)
    for row in table:
        assert row["p90"] >= row["p75"] >= row["p50"]

    preds = apply_bucket_table(holdout_probs, edges, table)
    overall = evaluate_candidate("empirical", holdout_delay, preds)
    assert overall["coverage_p50"] == pytest.approx(0.5, abs=0.05)
    assert overall["coverage_p75"] == pytest.approx(0.75, abs=0.05)
    assert overall["coverage_p90"] == pytest.approx(0.9, abs=0.05)

    # Verify per-bucket sample counts and out-of-sample coverage
    bucket_idx = np.clip(np.searchsorted(edges[1:-1], holdout_probs, side="right"), 0, len(table) - 1)
    total_holdout = 0
    for b in range(len(table)):
        mask = bucket_idx == b
        count = int(mask.sum())
        assert count >= 100
        total_holdout += count
        cov50 = empirical_coverage(holdout_delay[mask], preds["p50"][mask])
        cov90 = empirical_coverage(holdout_delay[mask], preds["p90"][mask])
        assert 0.35 <= cov50 <= 0.65
        assert 0.80 <= cov90 <= 0.98
    assert total_holdout == len(holdout_delay)


def test_build_network_scenarios_rejects_missing_duplicate_or_invalid_predictions():
    flights = pd.DataFrame([
        {"flight_id": "F1", "initial_delay_minutes": 10},
        {"flight_id": "F2", "initial_delay_minutes": 0},
    ])

    # Missing flight F2
    incomplete = pd.DataFrame([{"flight_id": "F1", "delay_probability": 0.4, "cancellation_probability": 0.05}])
    with pytest.raises(ValueError, match="coverage mismatch"):
        build_network_scenarios(flights, incomplete)

    # Unexpected extra flight F3
    unexpected = pd.DataFrame([
        {"flight_id": "F1", "delay_probability": 0.4, "cancellation_probability": 0.05},
        {"flight_id": "F2", "delay_probability": 0.2, "cancellation_probability": 0.02},
        {"flight_id": "F3", "delay_probability": 0.3, "cancellation_probability": 0.01},
    ])
    with pytest.raises(ValueError, match="coverage mismatch"):
        build_network_scenarios(flights, unexpected)

    # Duplicate flight_id
    duplicate = pd.DataFrame([
        {"flight_id": "F1", "delay_probability": 0.4, "cancellation_probability": 0.05},
        {"flight_id": "F1", "delay_probability": 0.5, "cancellation_probability": 0.05},
    ])
    with pytest.raises(ValueError, match="duplicate flight_id"):
        build_network_scenarios(flights, duplicate)

    # Null or out-of-range probabilities
    for bad_val in (np.nan, -0.1, 1.2, np.inf):
        bad_df = pd.DataFrame([
            {"flight_id": "F1", "delay_probability": bad_val, "cancellation_probability": 0.05},
            {"flight_id": "F2", "delay_probability": 0.2, "cancellation_probability": 0.02},
        ])
        with pytest.raises(ValueError):
            build_network_scenarios(flights, bad_df)


def test_point_estimate_used_as_all_quantiles_has_worse_pinball_than_true_quantiles():
    """A degenerate 'quantile' estimator (same point value for every
    level) should score worse on pinball loss than genuinely different
    per-level quantile estimates -- this is the comparison the
    severity-alternatives script is built to make."""
    rng = np.random.default_rng(1)
    y_true = rng.gamma(shape=2.0, scale=15.0, size=2000)

    point_pred = np.full_like(y_true, np.mean(y_true))
    genuine_quantiles = {
        level_key(q): np.full_like(y_true, np.quantile(y_true, q)) for q in (0.5, 0.75, 0.9)
    }
    point_as_quantiles = {level_key(q): point_pred for q in (0.5, 0.75, 0.9)}

    point_result = evaluate_candidate("point", y_true, point_as_quantiles)
    genuine_result = evaluate_candidate("genuine", y_true, genuine_quantiles)

    assert genuine_result["mean_pinball_loss"] < point_result["mean_pinball_loss"]
