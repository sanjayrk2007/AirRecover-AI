import pytest

from src.optimization.common_objective_evaluator import evaluate_common_usd_objective


def test_evaluate_common_usd_manual_example_no_cancellations():
    # Two flights, two scenarios (weights 0.6 and 0.4)
    # F1: delay 30 in S1, 80 in S2 -> excess 0 in S1, 20 in S2
    # F2: delay 70 in S1, 50 in S2 -> excess 10 in S1, 0 in S2
    # S1 delay cost = 1.20 * (30 + 70) = 120.0; excess = 6.0 * (0 + 10) = 60.0 -> 180.0
    # S2 delay cost = 1.20 * (80 + 50) = 156.0; excess = 6.0 * (20 + 0) = 120.0 -> 276.0
    # Expected = 0.6 * 180.0 + 0.4 * 276.0 = 108.0 + 110.4 = 218.4
    res = evaluate_common_usd_objective(
        flight_ids=["F1", "F2"],
        cancelled_by_flight={"F1": False, "F2": False},
        scenario_weights={"S1": 0.6, "S2": 0.4},
        scenario_delays_min={
            "S1": {"F1": 30.0, "F2": 70.0},
            "S2": {"F1": 80.0, "F2": 50.0},
        },
    )
    assert res.cancelled_flights == 0
    assert res.operated_flights == 2
    assert res.cancellation_cost_usd == pytest.approx(0.0)
    assert res.expected_delay_cost_usd == pytest.approx(0.6 * 120.0 + 0.4 * 156.0)
    assert res.expected_excess_penalty_usd == pytest.approx(0.6 * 60.0 + 0.4 * 120.0)
    assert res.total_expected_cost_usd == pytest.approx(218.4)
    assert res.expected_flights_over_60_min == pytest.approx(1.0)


def test_evaluate_common_usd_with_cancellation_ignores_cancelled_delay():
    # F1 cancelled ($600), F2 has 90 min delay (excess 30 min) in single scenario
    # Expected = 600 + 1.20 * 90 + 6.0 * 30 = 600 + 108 + 180 = 888.0
    res = evaluate_common_usd_objective(
        flight_ids=["F1", "F2"],
        cancelled_by_flight={"F1": True, "F2": False},
        scenario_weights={"S1": 1.0},
        scenario_delays_min={"S1": {"F1": 999.0, "F2": 90.0}},
    )
    assert res.cancelled_flights == 1
    assert res.operated_flights == 1
    assert res.cancellation_cost_usd == pytest.approx(600.0)
    assert res.expected_delay_cost_usd == pytest.approx(108.0)
    assert res.expected_excess_penalty_usd == pytest.approx(180.0)
    assert res.total_expected_cost_usd == pytest.approx(888.0)


def test_evaluate_common_usd_rejects_bad_weights():
    with pytest.raises(ValueError, match="sum to 1.0"):
        evaluate_common_usd_objective(
            flight_ids=["F1"],
            cancelled_by_flight={"F1": False},
            scenario_weights={"S1": 0.5, "S2": 0.4},
            scenario_delays_min={"S1": {"F1": 0.0}, "S2": {"F1": 0.0}},
        )


# --- Additional input validation tests ---

VALID_ARGS = {
    "flight_ids": ["F1"],
    "cancelled_by_flight": {"F1": False},
    "scenario_weights": {"S1": 1.0},
    "scenario_delays_min": {"S1": {"F1": 30.0}},
}


def test_rejects_empty_flight_ids():
    args = {**VALID_ARGS, "flight_ids": []}
    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_common_usd_objective(**args)


def test_rejects_duplicate_flight_ids():
    args = {**VALID_ARGS, "flight_ids": ["F1", "F1"]}
    with pytest.raises(ValueError, match="duplicates"):
        evaluate_common_usd_objective(**args)


def test_rejects_missing_cancellation_flag():
    args = {**VALID_ARGS, "cancelled_by_flight": {}}
    with pytest.raises(ValueError, match="Missing cancellation flags"):
        evaluate_common_usd_objective(**args)


@pytest.mark.parametrize("invalid_flag", ["False", 0, 1, None])
def test_rejects_non_boolean_cancellation_flags(invalid_flag):
    args = {
        **VALID_ARGS,
        "cancelled_by_flight": {"F1": invalid_flag},
    }
    with pytest.raises(ValueError, match="must be a boolean"):
        evaluate_common_usd_objective(**args)


def test_rejects_unexpected_cancellation_flag():
    args = {
        **VALID_ARGS,
        "cancelled_by_flight": {"F1": False, "F2": True},
    }
    with pytest.raises(ValueError, match="unknown flights"):
        evaluate_common_usd_objective(**args)


@pytest.mark.parametrize("invalid_weight", [-0.1, float("nan"), float("inf")])
def test_rejects_invalid_scenario_weights(invalid_weight):
    args = {
        **VALID_ARGS,
        "scenario_weights": {"S1": invalid_weight},
    }
    with pytest.raises(ValueError):
        evaluate_common_usd_objective(**args)


@pytest.mark.parametrize(
    "parameter",
    [
        "cancellation_cost_usd",
        "delay_cost_per_min_usd",
        "excess_delay_penalty_per_min_usd",
        "delay_threshold_min",
    ],
)
@pytest.mark.parametrize("invalid_value", [-1.0, float("nan"), float("inf")])
def test_rejects_invalid_costs_and_thresholds(parameter, invalid_value):
    args = {**VALID_ARGS, parameter: invalid_value}
    with pytest.raises(ValueError):
        evaluate_common_usd_objective(**args)


@pytest.mark.parametrize("invalid_delay", [-1.0, float("nan"), float("inf")])
def test_rejects_invalid_operated_flight_delays(invalid_delay):
    args = {
        **VALID_ARGS,
        "scenario_delays_min": {"S1": {"F1": invalid_delay}},
    }
    with pytest.raises(ValueError):
        evaluate_common_usd_objective(**args)


def test_rejects_missing_operated_flight_delay():
    args = {
        **VALID_ARGS,
        "scenario_delays_min": {"S1": {}},
    }
    with pytest.raises(ValueError, match="Missing delay"):
        evaluate_common_usd_objective(**args)


def test_rejects_missing_scenario():
    args = {
        **VALID_ARGS,
        "scenario_delays_min": {},
    }
    with pytest.raises(ValueError, match="Missing scenario"):
        evaluate_common_usd_objective(**args)
