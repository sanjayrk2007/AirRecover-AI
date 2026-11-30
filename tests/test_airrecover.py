import numpy as np
import pandas as pd
import pytest

from src.ml.build_cancellation_features_v2 import compute_rolling_group_stats
from src.ml.evaluate_cancellation_v2_features import add_bayesian_smoothed_rates
from src.ml.inference import DisruptionPredictor
from src.optimization.optimize_recovery import (
    optimize_recovery_exact,
    simulate_network,
    validate_network_and_constraints,
)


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
    sample = pd.read_csv("data/processed/ml/cancellation_v2/cancellation_q3_v2.csv", nrows=3)
    preds = predictor.predict_batch(sample)
    assert len(preds) == 3
    for p in preds:
        assert 0.0 <= p["delay_probability"] <= 1.0
        assert p["delay_severity_minutes"] >= 0.0
        assert 0.0 <= p["cancellation_probability"] <= 1.0
        assert p["risk_level"] in {"LOW", "MODERATE", "HIGH"}
        assert any("low-confidence" in w for w in p["warnings"])

    single = predictor.predict_one(sample.iloc[0].to_dict())
    assert single["delay_probability"] == preds[0]["delay_probability"]

    # Missing required column must raise ValueError
    bad = sample.drop(columns=["distance"])
    with pytest.raises(ValueError, match="Missing required input features"):
        predictor.predict_batch(bad)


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
