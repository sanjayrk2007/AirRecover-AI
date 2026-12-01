from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.build_cancellation_features_v2 import compute_rolling_group_stats
from src.ml.evaluate_cancellation_v2_features import add_bayesian_smoothed_rates
from src.ml.inference import DisruptionPredictor
from src.optimization.optimize_recovery import (
    optimize_expected_under_ml_scenarios,
    optimize_recovery_exact,
    simulate_network,
    validate_network_and_constraints,
)

# Small, checked-in synthetic fixture -- NOT under data/processed/, which
# is gitignored. The original test read a row of real BTS-derived data
# from data/processed/ml/cancellation_v2/cancellation_q3_v2.csv, which
# does not exist on a fresh clone (confirmed: `pytest` on a clean
# checkout fails with FileNotFoundError on that path). This fixture
# contains hand-built, non-sensitive synthetic values covering every
# feature DisruptionPredictor requires, so the test is reproducible
# without any local/ignored data generation step.
FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "sample_flights.csv"


def test_no_future_leakage_in_rolling_features():
    hist = pd.DataFrame({
        "FlightDate": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
        "Origin": ["DFW", "DFW", "DFW"],
        "Dest": ["ORD", "ORD", "ORD"],
        "Cancelled": [0, 1, 0],
        "DepDelay": [0.0, np.nan, 30.0],
    })
    date_idx = pd.date_range("2025-01-01", "2025-01-03", freq="D")
    feats = compute_rolling_group_stats(hist, ["Origin"], "origin", windows=(1, 7), date_index=date_idx)

    # Day 1 must have NaN prior scheduled flights and NaN rate (no prior day)
    d1 = feats[feats["FlightDate"] == "2025-01-01"].iloc[0]
    assert np.isnan(d1["origin_sched_flights_1d"])
    assert np.isnan(d1["origin_cancel_rate_1d"])

    # Day 2 sees only Day 1 (0 cancelled / 1 scheduled)
    d2 = feats[feats["FlightDate"] == "2025-01-02"].iloc[0]
    assert d2["origin_sched_flights_1d"] == 1
    assert d2["origin_cancel_rate_1d"] == 0.0

    # Day 3 sees Day 2 cancellation (1 cancelled / 1 scheduled in 1d; 1 / 2 in 7d)
    d3 = feats[feats["FlightDate"] == "2025-01-03"].iloc[0]
    assert d3["origin_cancel_rate_1d"] == 1.0
    assert d3["origin_cancel_rate_7d"] == pytest.approx(0.5)


def test_bayesian_smoothing_zero_denominator():
    df = pd.DataFrame({
        "origin_cancelled_7d": [0.0, 2.0],
        "origin_sched_flights_7d": [0.0, 2.0],
        "origin_cancelled_28d": [0.0, 2.0],
        "origin_sched_flights_28d": [0.0, 10.0],
        "route_cancelled_7d": [0.0, 1.0],
        "route_sched_flights_7d": [0.0, 1.0],
        "route_cancelled_28d": [0.0, 1.0],
        "route_sched_flights_28d": [0.0, 5.0],
    })
    out = add_bayesian_smoothed_rates(df, prior_rate=0.02, alpha=30)
    assert out.loc[0, "origin_cancel_rate_7d_smooth"] == pytest.approx(0.02)
    assert out.loc[1, "route_cancel_rate_7d_smooth"] == pytest.approx((1.0 + 30 * 0.02) / (1.0 + 30))


def test_unified_inference_validation_and_prediction():
    predictor = DisruptionPredictor()
    sample = pd.read_csv(FIXTURE_PATH, nrows=3)
    preds = predictor.predict_batch(sample)
    assert len(preds) == 3
    for p in preds:
        assert 0.0 <= p["delay_probability"] <= 1.0
        assert p["delay_severity_minutes"] >= 0.0
        assert 0.0 <= p["cancellation_probability"] <= 1.0
        assert p["risk_level"] in {"LOW", "MODERATE", "HIGH"}
        assert any("low-confidence" in w for w in p["warnings"])
        # Delay prediction/threshold must be explicit and traceable to a
        # labeled source rather than an unexplained magic number.
        assert isinstance(p["delay_prediction"], bool)
        assert p["delay_threshold_source"] in {
            "q1q2_holdout_validated",
            "provisional_unvalidated",
        }

    single = predictor.predict_one(sample.iloc[0].to_dict())
    assert single["delay_probability"] == preds[0]["delay_probability"]

    # Missing required column must raise ValueError -- an unscoreable
    # flight must never be silently treated as low risk.
    bad = sample.drop(columns=["distance"])
    with pytest.raises(ValueError, match="Missing required input features"):
        predictor.predict_batch(bad)


def test_risk_level_excludes_regression_output():
    """risk_level must be derived only from the (calibrated) delay
    probability and its validated/provisional threshold -- never from
    the delay-minutes regression, which has ~0 retrospective R^2
    (see reports/level_3/delay_regression/). Previously, a large
    regression estimate (>= 45 min) could push risk_level to HIGH on
    its own even when the delay probability was low."""
    predictor = DisruptionPredictor()
    sample = pd.read_csv(FIXTURE_PATH, nrows=1)

    low_risk_level = predictor.predict_batch(sample)[0]["risk_level"]

    # Force the regressor to output an extreme delay estimate and
    # confirm risk_level is unaffected.
    class _ExtremeRegressor:
        def predict(self, X):
            return np.full(len(X), 500.0)

    predictor.delay_reg = _ExtremeRegressor()
    high_regression_level = predictor.predict_batch(sample)[0]["risk_level"]

    assert high_regression_level == low_risk_level


def test_delay_threshold_fallback_is_labeled_provisional():
    """When no calibrated artifact/metadata is present, inference must
    use a clearly-labeled provisional threshold and say so in
    warnings, rather than silently reusing an unexplained hardcoded
    number."""
    predictor = DisruptionPredictor()
    if predictor.delay_threshold_source != "provisional_unvalidated":
        pytest.skip("A calibrated delay classifier artifact is present in this environment.")

    sample = pd.read_csv(FIXTURE_PATH, nrows=1)
    pred = predictor.predict_batch(sample)[0]
    assert pred["delay_threshold_source"] == "provisional_unvalidated"
    assert any("unvalidated provisional threshold" in w for w in pred["warnings"])
    assert pred["calibrated"] is False


def test_synthetic_network_and_optimizer_constraints():
    aircraft = pd.DataFrame([
        {"aircraft_id": "AC1", "aircraft_type": "A320", "home_base": "DFW", "min_turnaround_min": 45}
    ])
    flights = pd.DataFrame([
        {
            "flight_id": "F1", "aircraft_id": "AC1", "origin": "DFW", "destination": "ORD",
            "scheduled_departure_utc": pd.Timestamp("2026-06-15 08:00", tz="UTC"),
            "scheduled_arrival_utc": pd.Timestamp("2026-06-15 10:00", tz="UTC"),
            "initial_delay_minutes": 40,
        },
        {
            "flight_id": "F2", "aircraft_id": "AC1", "origin": "ORD", "destination": "DFW",
            "scheduled_departure_utc": pd.Timestamp("2026-06-15 10:55", tz="UTC"),
            "scheduled_arrival_utc": pd.Timestamp("2026-06-15 13:00", tz="UTC"),
            "initial_delay_minutes": 0,
        },
    ])
    validate_network_and_constraints(flights, aircraft)

    # First-leg turnaround action must be rejected
    with pytest.raises(ValueError, match="infeasible on first rotation leg"):
        simulate_network(flights, aircraft, {"F1": "rapid_turnaround_team"})

    # Zero-delay initial_disruption_response must be rejected
    with pytest.raises(ValueError, match="infeasible on zero-delay flight"):
        simulate_network(flights, aircraft, {"F2": "initial_disruption_response"})

    # Budget constraint must be respected
    plan, sim = optimize_recovery_exact(flights, aircraft, lambda_cost=0.001, budget_inr=3000)
    assert int(sim["action_cost_inr"].sum()) <= 3000
    assert int(sim["departure_delay_min"].sum()) <= 70  # baseline is 40 + 30 = 70

    # Safety turnaround violation must fail validation
    bad_flights = flights.copy()
    bad_flights.loc[1, "scheduled_departure_utc"] = pd.Timestamp("2026-06-15 10:20", tz="UTC")
    with pytest.raises(ValueError, match="safety minimum"):
        validate_network_and_constraints(bad_flights, aircraft)



def _small_ml_to_or_network():
    aircraft = pd.DataFrame([
        {
            "aircraft_id": "AC1",
            "aircraft_type": "A320",
            "home_base": "DFW",
            "min_turnaround_min": 45,
        }
    ])

    flights = pd.DataFrame([
        {
            "flight_id": "F1",
            "aircraft_id": "AC1",
            "origin": "DFW",
            "destination": "ORD",
            "scheduled_departure_utc": pd.Timestamp("2026-06-15 08:00", tz="UTC"),
            "scheduled_arrival_utc": pd.Timestamp("2026-06-15 10:00", tz="UTC"),
            "initial_delay_minutes": 40,
        },
        {
            "flight_id": "F2",
            "aircraft_id": "AC1",
            "origin": "ORD",
            "destination": "DFW",
            "scheduled_departure_utc": pd.Timestamp("2026-06-15 10:55", tz="UTC"),
            "scheduled_arrival_utc": pd.Timestamp("2026-06-15 13:00", tz="UTC"),
            "initial_delay_minutes": 0,
        },
    ])

    return aircraft, flights


def test_ml_to_or_scenario_assumptions_and_alignment():
    aircraft, flights = _small_ml_to_or_network()

    # Deliberately omit delay_severity_minutes: regression output must not
    # be required by or influence the recovery optimizer.
    predictions = pd.DataFrame([
        {
            "flight_id": "F2",
            "delay_probability": 0.80,
            "cancellation_probability": 0.10,
        },
        {
            "flight_id": "F1",
            "delay_probability": 0.20,
            "cancellation_probability": 0.05,
        },
    ])

    result = optimize_expected_under_ml_scenarios(
        flights, aircraft, predictions, lambda_cost=0.002
    )

    scenario_names = {s["scenario"] for s in result["scenarios"]}
    assert scenario_names == {
        "nominal",
        "delay_p50",
        "delay_p75",
        "delay_p90",
        "delay_tail",
        "cancellation_stress",
    }
    assert sum(s["weight"] for s in result["scenarios"]) == pytest.approx(1.0)
    assert "scenario_framework_assumptions" in result
    assert np.isfinite(result["objective_value"])


def test_ml_to_or_rejects_incomplete_or_duplicate_predictions():
    aircraft, flights = _small_ml_to_or_network()

    incomplete = pd.DataFrame([
        {
            "flight_id": "F1",
            "delay_probability": 0.4,
            "cancellation_probability": 0.1,
        }
    ])
    with pytest.raises(ValueError, match="coverage mismatch"):
        optimize_expected_under_ml_scenarios(flights, aircraft, incomplete)

    duplicate = pd.DataFrame([
        {
            "flight_id": "F1",
            "delay_probability": 0.4,
            "cancellation_probability": 0.1,
        },
        {
            "flight_id": "F1",
            "delay_probability": 0.5,
            "cancellation_probability": 0.2,
        },
    ])
    with pytest.raises(ValueError, match="duplicate flight_id"):
        optimize_expected_under_ml_scenarios(flights, aircraft, duplicate)


@pytest.mark.parametrize(
    "column,bad_value",
    [
        ("delay_probability", 1.2),
        ("delay_probability", np.nan),
        ("cancellation_probability", -0.1),
        ("cancellation_probability", np.inf),
    ],
)
def test_ml_to_or_rejects_invalid_probabilities(column, bad_value):
    aircraft, flights = _small_ml_to_or_network()

    predictions = pd.DataFrame([
        {
            "flight_id": "F1",
            "delay_probability": 0.4,
            "cancellation_probability": 0.1,
        },
        {
            "flight_id": "F2",
            "delay_probability": 0.6,
            "cancellation_probability": 0.2,
        },
    ])
    predictions.loc[0, column] = bad_value

    with pytest.raises(ValueError):
        optimize_expected_under_ml_scenarios(flights, aircraft, predictions)


def test_ml_to_or_raises_when_no_plan_satisfies_budget():
    aircraft, flights = _small_ml_to_or_network()
    predictions = pd.DataFrame([
        {"flight_id": "F1", "delay_probability": 0.4, "cancellation_probability": 0.05},
        {"flight_id": "F2", "delay_probability": 0.6, "cancellation_probability": 0.05},
    ])
    with pytest.raises(ValueError, match="No feasible recovery plan satisfies the supplied budget"):
        optimize_expected_under_ml_scenarios(flights, aircraft, predictions, budget_inr=-1)
