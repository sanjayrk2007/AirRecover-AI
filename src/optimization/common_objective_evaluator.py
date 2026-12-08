"""Independent common USD objective evaluator for MILP vs Heuristic comparison.

Evaluates any recovery plan under the MILP v1.0 illustrative USD cost semantics:
    C_common = 600 * sum_i(y_i) + sum_omega p_omega * sum_i [1.20 * d_{i,omega} + 6.0 * e_{i,omega}]
where e_{i,omega} = max(0, d_{i,omega} - 60).

Heuristic INR intervention costs are NEVER converted to or combined with USD.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

import pandas as pd

DEFAULT_CANCELLATION_COST_USD = 600.0
DEFAULT_DELAY_COST_PER_MIN_USD = 1.20
DEFAULT_EXCESS_DELAY_PENALTY_PER_MIN_USD = 6.00
DEFAULT_DELAY_THRESHOLD_MIN = 60.0


@dataclass(frozen=True)
class CommonEvaluationResult:
    """Structured common USD evaluation across all scenarios."""

    total_expected_cost_usd: float
    cancellation_cost_usd: float
    expected_delay_cost_usd: float
    expected_excess_penalty_usd: float
    cancelled_flights: int
    operated_flights: int
    expected_total_delay_min: float
    expected_excess_delay_min: float
    expected_flights_over_60_min: float
    per_scenario_df: pd.DataFrame


def _validated_nonnegative_float(value: float, name: str) -> float:
    """Convert a numeric input to float and reject invalid values."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite, non-negative number.") from exc

    if not isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite, non-negative number.")

    return result


def evaluate_common_usd_objective(
    flight_ids: Sequence[str],
    cancelled_by_flight: Mapping[str, bool],
    scenario_weights: Mapping[str, float],
    scenario_delays_min: Mapping[str, Mapping[str, float]],
    cancellation_cost_usd: float = DEFAULT_CANCELLATION_COST_USD,
    delay_cost_per_min_usd: float = DEFAULT_DELAY_COST_PER_MIN_USD,
    excess_delay_penalty_per_min_usd: float = DEFAULT_EXCESS_DELAY_PENALTY_PER_MIN_USD,
    delay_threshold_min: float = DEFAULT_DELAY_THRESHOLD_MIN,
) -> CommonEvaluationResult:
    """Compute common expected USD cost and per-scenario breakdown."""

    # Validate flight IDs.
    flight_list = [str(fid) for fid in flight_ids]

    if not flight_list:
        raise ValueError("flight_ids must not be empty.")

    if any(not fid.strip() for fid in flight_list):
        raise ValueError("flight_ids must not contain empty IDs.")

    if len(flight_list) != len(set(flight_list)):
        raise ValueError("flight_ids must not contain duplicates.")

    # Validate cancellation flags.
    missing_flags = set(flight_list) - set(cancelled_by_flight)
    if missing_flags:
        raise ValueError(
            f"Missing cancellation flags for flights: {sorted(missing_flags)}."
        )

    unexpected_flags = set(cancelled_by_flight) - set(flight_list)
    if unexpected_flags:
        raise ValueError(
            f"Cancellation flags contain unknown flights: {sorted(unexpected_flags)}."
        )

    cancelled_flags = {}
    for fid in flight_list:
        flag = cancelled_by_flight[fid]
        if not isinstance(flag, bool):
            raise ValueError(
                f"Cancellation flag for flight {fid!r} must be a boolean."
            )
        cancelled_flags[fid] = flag

    cancelled_count = sum(cancelled_flags.values())
    operated_count = len(flight_list) - cancelled_count

    # Validate objective parameters.
    cancellation_cost_usd = _validated_nonnegative_float(
        cancellation_cost_usd, "cancellation_cost_usd"
    )
    delay_cost_per_min_usd = _validated_nonnegative_float(
        delay_cost_per_min_usd, "delay_cost_per_min_usd"
    )
    excess_delay_penalty_per_min_usd = _validated_nonnegative_float(
        excess_delay_penalty_per_min_usd,
        "excess_delay_penalty_per_min_usd",
    )
    delay_threshold_min = _validated_nonnegative_float(
        delay_threshold_min, "delay_threshold_min"
    )

    # Validate scenario weights.
    if not scenario_weights:
        raise ValueError("scenario_weights must not be empty.")

    validated_weights = {}
    for omega, raw_weight in scenario_weights.items():
        validated_weights[omega] = _validated_nonnegative_float(
            raw_weight, f"scenario weight for {omega!r}"
        )

    weight_sum = sum(validated_weights.values())
    if not isfinite(weight_sum) or abs(weight_sum - 1.0) > 1e-5:
        raise ValueError(
            f"scenario_weights must sum to 1.0, got {weight_sum:.8f}."
        )

    cancel_cost_usd = cancellation_cost_usd * cancelled_count

    scenario_rows = []
    exp_delay_cost_usd = 0.0
    exp_excess_penalty_usd = 0.0
    exp_total_delay_min = 0.0
    exp_excess_delay_min = 0.0
    exp_flights_over_threshold = 0.0

    for omega, p_omega in validated_weights.items():
        if omega not in scenario_delays_min:
            raise ValueError(
                f"Missing scenario {omega!r} in scenario_delays_min."
            )

        delays_map = scenario_delays_min[omega]

        scen_delay_min = 0.0
        scen_excess_min = 0.0
        scen_over_threshold = 0.0

        for fid in flight_list:
            if cancelled_flags[fid]:
                d_val = 0.0
            else:
                if fid not in delays_map:
                    raise ValueError(
                        f"Missing delay for flight {fid!r} "
                        f"in scenario {omega!r}."
                    )

                d_val = _validated_nonnegative_float(
                    delays_map[fid],
                    f"delay for flight {fid!r} in scenario {omega!r}",
                )

            e_val = max(0.0, d_val - delay_threshold_min)

            scen_delay_min += d_val
            scen_excess_min += e_val

            if d_val > delay_threshold_min:
                scen_over_threshold += 1.0

        scen_delay_cost_usd = delay_cost_per_min_usd * scen_delay_min
        scen_excess_cost_usd = (
            excess_delay_penalty_per_min_usd * scen_excess_min
        )
        scen_total_usd = (
            cancel_cost_usd
            + scen_delay_cost_usd
            + scen_excess_cost_usd
        )

        exp_delay_cost_usd += p_omega * scen_delay_cost_usd
        exp_excess_penalty_usd += p_omega * scen_excess_cost_usd
        exp_total_delay_min += p_omega * scen_delay_min
        exp_excess_delay_min += p_omega * scen_excess_min
        exp_flights_over_threshold += p_omega * scen_over_threshold

        scenario_rows.append(
            {
                "scenario": omega,
                "weight": p_omega,
                "cancellation_cost_usd": cancel_cost_usd,
                "delay_cost_usd": scen_delay_cost_usd,
                "excess_penalty_usd": scen_excess_cost_usd,
                "total_cost_usd": scen_total_usd,
                "total_delay_min": scen_delay_min,
                "excess_delay_min": scen_excess_min,
                "flights_over_60_min": int(scen_over_threshold),
            }
        )

    total_expected_usd = (
        cancel_cost_usd
        + exp_delay_cost_usd
        + exp_excess_penalty_usd
    )

    return CommonEvaluationResult(
        total_expected_cost_usd=total_expected_usd,
        cancellation_cost_usd=cancel_cost_usd,
        expected_delay_cost_usd=exp_delay_cost_usd,
        expected_excess_penalty_usd=exp_excess_penalty_usd,
        cancelled_flights=cancelled_count,
        operated_flights=operated_count,
        expected_total_delay_min=exp_total_delay_min,
        expected_excess_delay_min=exp_excess_delay_min,
        expected_flights_over_60_min=exp_flights_over_threshold,
        per_scenario_df=pd.DataFrame(scenario_rows),
    )


def evaluate_milp_solution_common_usd(
    milp_solution: dict,
    scenario_weights: Mapping[str, float],
) -> CommonEvaluationResult:
    """Evaluate a MILP solution dict from extract_and_validate_solution()."""

    plan_df: pd.DataFrame = milp_solution["recovery_plan"]

    required_columns = {"flight_id", "cancelled"}
    missing_columns = required_columns - set(plan_df.columns)

    if missing_columns:
        raise ValueError(
            f"MILP recovery_plan missing columns: {sorted(missing_columns)}."
        )

    flight_ids = plan_df["flight_id"].astype(str).tolist()
    cancelled_by_flight = dict(
        zip(flight_ids, plan_df["cancelled"].tolist())
    )

    scenario_delays_min: dict[str, dict[str, float]] = {}

    for omega in scenario_weights:
        col = f"delay_{omega}_min"

        if col not in plan_df.columns:
            raise ValueError(
                f"MILP recovery_plan missing column {col!r}."
            )

        scenario_delays_min[omega] = dict(
            zip(flight_ids, plan_df[col].tolist())
        )

    return evaluate_common_usd_objective(
        flight_ids=flight_ids,
        cancelled_by_flight=cancelled_by_flight,
        scenario_weights=scenario_weights,
        scenario_delays_min=scenario_delays_min,
    )
