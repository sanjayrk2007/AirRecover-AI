
"""Task 6: Scenario Robustness Analysis (Experiments 6A, 6B, and 6C).

6A — Disruption likelihood: low (0.5x), moderate (1.0x), high (2.0x) delay probabilities.
6B — Disruption severity: moderate (120m), severe (240m), extreme (360m) F001 initial delay.
6C — Correlated disruptions: synthetic DFW weather common-event scenario.

Usage:
    .venv/bin/python scripts/run_scenario_robustness.py [--experiment {6a,6b,6c,all}]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml.inference import DisruptionPredictor
from src.optimization.common_objective_evaluator import (
    evaluate_milp_solution_common_usd,
)
from src.optimization.milp_arcs import build_sequencing_arcs
from src.optimization.milp_inputs import (
    MilpInputs,
    build_compatibility_matrix,
    build_initial_availability_big_m_matrix,
    build_initial_location_indicator,
    compute_objective_delay_upper_bounds,
    compute_objective_upper_bound,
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
    validate_operating_date,
    validate_penalty_ordering,
    validate_utc_timestamps,
)
from src.optimization.milp_model import (
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)
from src.optimization.scenario_framework import (
    ScenarioSpec,
    build_network_scenarios,
    validate_scenario_weights,
)


FIXTURE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "sample_or_demo_flights.csv"
)

OUTPUT_DIR = (
    REPO_ROOT / "reports" / "level_4" / "scenario_robustness"
)

F001_INITIAL_DELAY = 120

CONDITIONS = {
    "low": 0.5,
    "moderate": 1.0,
    "high": 2.0,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_fixed_ml_predictions(
    flights: pd.DataFrame,
) -> pd.DataFrame:
    """Generate illustrative fixture-derived predictions once."""

    sample = pd.read_csv(FIXTURE_PATH)

    if len(sample) < len(flights):
        raise ValueError("ML fixture has fewer rows than operational flights.")

    sample = sample.iloc[:len(flights)].copy()

    predictor = DisruptionPredictor()
    predictions = predictor.predict_batch(sample)

    rows = []

    for fid, pred in zip(flights["flight_id"].astype(str), predictions):
        rows.append({
            "flight_id": fid,
            "delay_probability": float(pred["delay_probability"]),
            "delay_severity_minutes": float(
                pred["delay_severity_minutes"]
            ),
            "cancellation_probability": float(
                pred["cancellation_probability"]
            ),
        })

    return pd.DataFrame(rows)


def assemble_inputs_with_scenarios(
    flights: pd.DataFrame,
    scenarios: list,
) -> MilpInputs:
    """Build validated MILP inputs using supplied scenarios."""

    aircraft = load_aircraft()
    flight_params = load_milp_flight_params()
    aircraft_params = load_milp_aircraft_params()
    model_params = load_milp_model_params()

    validate_operating_date(flights)
    validate_utc_timestamps(
        flights,
        ["scheduled_departure_utc", "scheduled_arrival_utc"],
    )
    validate_aircraft_params(aircraft, aircraft_params)
    validate_flight_params(flights, flight_params, aircraft)
    validate_model_params(model_params)
    validate_penalty_ordering(flight_params, model_params)
    validate_initial_location_consistency(aircraft, flights)

    compatibility = build_compatibility_matrix(
        flights, aircraft, flight_params
    )
    validate_compatibility_matrix(
        compatibility, flights, aircraft
    )

    initial_location = build_initial_location_indicator(
        flights, aircraft
    )

    initial_availability = build_initial_availability_big_m_matrix(
        flights, aircraft_params
    )

    retained = validate_and_filter_scenarios(scenarios)

    weights = scenario_weights(retained)
    b_i_omega = extract_b_i_omega(retained)

    objective_upper_bound = compute_objective_upper_bound(
        flight_params
    )

    # Important: recalculate these bounds because scenario weights
    # differ between low, moderate, and high likelihood conditions.
    delay_upper_bound = compute_objective_delay_upper_bounds(
        flight_params,
        retained,
        objective_upper_bound_usd=objective_upper_bound,
    )

    return MilpInputs(
        flights=flights,
        aircraft=aircraft,
        flight_params=flight_params,
        aircraft_params=aircraft_params,
        model_params=model_params,
        compatibility_matrix=compatibility,
        initial_location_indicator=initial_location,
        initial_availability_big_m=initial_availability,
        objective_upper_bound_usd=objective_upper_bound,
        delay_upper_bound_min=delay_upper_bound,
        b_i_omega=b_i_omega,
        scenario_weights=weights,
    )


def build_condition_scenarios(
    flights: pd.DataFrame,
    fixed_predictions: pd.DataFrame,
    baseline_scenarios: list,
    probability_factor: float,
) -> list:
    """Change scenario likelihoods without changing severity profiles."""

    stressed_predictions = fixed_predictions.copy()

    stressed_predictions["delay_probability"] = (
        stressed_predictions["delay_probability"] * probability_factor
    ).clip(upper=1.0)

    # Generate weights from the transformed predictions.
    stressed_scenarios = build_network_scenarios(
        flights,
        stressed_predictions,
    )

    baseline_names = [s.name for s in baseline_scenarios]
    stressed_names = [s.name for s in stressed_scenarios]

    if baseline_names != stressed_names:
        raise ValueError(
            "Scenario names/order differ between baseline and stressed sets."
        )

    stressed_weights = {
        s.name: float(s.weight)
        for s in stressed_scenarios
    }

    # Reuse the original scenario objects' flight profiles.
    # Only their probabilities are replaced.
    result = [
        replace(
            baseline_scenario,
            weight=stressed_weights[baseline_scenario.name],
        )
        for baseline_scenario in baseline_scenarios
    ]

    total_weight = sum(float(s.weight) for s in result)

    if abs(total_weight - 1.0) > 1e-6:
        raise ValueError(
            f"Scenario weights sum to {total_weight}, not 1."
        )

    return result


def run_experiment() -> pd.DataFrame:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    flights = load_flights()
    flights = flights.copy()

    flights.loc[
        flights["flight_id"] == "F001",
        "initial_delay_minutes",
    ] = F001_INITIAL_DELAY

    aircraft = load_aircraft()

    fixed_predictions = generate_fixed_ml_predictions(flights)

    # Construct the reference severity profiles exactly once.
    baseline_scenarios = build_network_scenarios(
        flights,
        fixed_predictions,
    )

    comparison_rows = []
    scenario_rows = []
    plan_rows = []

    for condition, factor in CONDITIONS.items():

        print(f"\nRunning {condition.upper()} likelihood (x{factor})")

        scenarios = build_condition_scenarios(
            flights,
            fixed_predictions,
            baseline_scenarios,
            factor,
        )

        # Assemble inputs using the exact scenarios evaluated below.
        milp_inputs = assemble_inputs_with_scenarios(
            flights,
            scenarios,
        )

        arcs = build_sequencing_arcs(
            milp_inputs.flights,
            milp_inputs.aircraft,
        )

        start = time.perf_counter()

        model, variables = build_milp_model(
            milp_inputs,
            arcs=arcs,
            name=f"AirRecover_6A_{condition}",
        )

        solve_result = solve_milp_model(
            model,
            time_limit_sec=60.0,
            msg=False,
        )

        runtime = time.perf_counter() - start

        solution = extract_and_validate_solution(
            model,
            variables,
            milp_inputs,
            arcs,
            solve_result,
        )

        evaluation = evaluate_milp_solution_common_usd(
            solution,
            milp_inputs.scenario_weights,
        )

        # Independent objective reconciliation.
        difference = abs(
            evaluation.total_expected_cost_usd
            - solution["objective_usd"]
        )

        if difference > 0.01:
            raise AssertionError(
                f"Objective mismatch in {condition}: ${difference:.4f}"
            )

        comparison_rows.append({
            "condition": condition,
            "delay_probability_factor": factor,
            "solver_status": solution["solver_status"],
            "objective_usd": round(
                evaluation.total_expected_cost_usd, 4
            ),
            "cancellation_cost_usd": round(
                evaluation.cancellation_cost_usd, 4
            ),
            "expected_delay_cost_usd": round(
                evaluation.expected_delay_cost_usd, 4
            ),
            "expected_excess_penalty_usd": round(
                evaluation.expected_excess_penalty_usd, 4
            ),
            "operated_flights": solution["operated_flights"],
            "cancelled_flights": solution["cancelled_flights"],
            "reassigned_flights": solution["reassigned_flights"],
            "expected_total_delay_min": round(
                evaluation.expected_total_delay_min, 4
            ),
            "expected_flights_over_60_min": round(
                evaluation.expected_flights_over_60_min, 4
            ),
            "runtime_sec": round(runtime, 4),
            "num_variables": len(model.variables()),
            "num_constraints": model.numConstraints(),
        })

        # Record scenario probabilities for reproducibility.
        for scenario in scenarios:
            scenario_rows.append({
                "condition": condition,
                "scenario": scenario.name,
                "weight": float(scenario.weight),
                "initial_delays": {
                    str(row["flight_id"]): float(
                        row["initial_delay_minutes"]
                    )
                    for _, row in scenario.flights.iterrows()
                },
            })

        # Record recovery decisions.
        for _, row in solution["recovery_plan"].iterrows():
            plan_rows.append({
                "condition": condition,
                "flight_id": row["flight_id"],
                "original_aircraft": row["original_aircraft"],
                "assigned_aircraft": row["assigned_aircraft"],
                "cancelled": bool(row["cancelled"]),
                "reassigned": (
                    not bool(row["cancelled"])
                    and row["assigned_aircraft"]
                    != row["original_aircraft"]
                ),
            })

        print(
            f"Status: {solution['solver_status']} | "
            f"Expected cost: ${evaluation.total_expected_cost_usd:,.2f} | "
            f"Cancelled: {solution['cancelled_flights']} | "
            f"Reassigned: {solution['reassigned_flights']}"
        )

    comparison_df = pd.DataFrame(comparison_rows)
    scenario_df = pd.DataFrame(scenario_rows)
    plan_df = pd.DataFrame(plan_rows)

    comparison_df.to_csv(
        OUTPUT_DIR / "probability_comparison.csv",
        index=False,
    )

    scenario_df.to_csv(
        OUTPUT_DIR / "scenario_weights_and_profiles.csv",
        index=False,
    )

    plan_df.to_csv(
        OUTPUT_DIR / "recovery_plans.csv",
        index=False,
    )

    print("\nTASK 6A COMPLETE")
    print(comparison_df.to_string(index=False))
    print(f"\nReports saved to: {OUTPUT_DIR}")

    return comparison_df


SEVERITY_CONDITIONS = {
    "moderate_120m": 120,
    "severe_240m": 240,
    "extreme_360m": 360,
}

DFW_WEATHER_DELAY_MINUTES = 90.0

CORRELATED_CONDITIONS = {
    "baseline_independent": 0.0,
    "dfw_correlated_moderate": 0.20,
    "dfw_correlated_high": 0.40,
}


def identify_dfw_affected_flights(flights: pd.DataFrame) -> list[str]:
    """Identify flights touching DFW (origin or destination) from the schedule."""
    mask = (flights["origin"].astype(str) == "DFW") | (
        flights["destination"].astype(str) == "DFW"
    )
    return flights.loc[mask, "flight_id"].astype(str).tolist()


def build_correlated_dfw_scenarios(
    flights: pd.DataFrame,
    baseline_scenarios: list[ScenarioSpec],
    weather_event_probability: float,
    weather_delay_minutes: float = DFW_WEATHER_DELAY_MINUTES,
) -> list[ScenarioSpec]:
    """Add a synthetic DFW weather common-event scenario with simultaneous delays.

    Synthetic probabilities are explicitly constructed (not empirically estimated):
    the common-event scenario receives `weather_event_probability`, and baseline
    scenarios are scaled by `(1.0 - weather_event_probability)`.
    """
    if not (0.0 <= weather_event_probability <= 1.0):
        raise ValueError(
            f"weather_event_probability must be in [0, 1], got {weather_event_probability}"
        )

    validate_scenario_weights(baseline_scenarios)

    if weather_event_probability == 0.0:
        return [replace(s) for s in baseline_scenarios]

    scale = 1.0 - weather_event_probability
    scaled_scenarios = [
        replace(s, weight=float(s.weight) * scale)
        for s in baseline_scenarios
    ]

    affected_ids = identify_dfw_affected_flights(flights)
    if not affected_ids:
        raise ValueError("No DFW-affected flights found in operational schedule.")

    weather_flights = flights.copy()
    mask = weather_flights["flight_id"].astype(str).isin(affected_ids)
    weather_flights.loc[mask, "initial_delay_minutes"] = (
        weather_flights.loc[mask, "initial_delay_minutes"].astype(float)
        + float(weather_delay_minutes)
    )

    weather_scenario = ScenarioSpec(
        name="dfw_weather_event",
        weight=float(weather_event_probability),
        flights=weather_flights,
        assumptions={
            "type": "synthetic_common_event",
            "airport": "DFW",
            "affected_flights": affected_ids,
            "added_delay_minutes": float(weather_delay_minutes),
            "probability_source": "synthetic_illustrative_not_empirical",
        },
    )

    combined = scaled_scenarios + [weather_scenario]
    validate_scenario_weights(combined)
    return combined


def solve_and_evaluate_condition(
    experiment_tag: str,
    condition: str,
    flights: pd.DataFrame,
    scenarios: list[ScenarioSpec],
    extra_metadata: dict,
) -> tuple[dict, list[dict], list[dict]]:
    """Build MILP, solve, validate, evaluate in common USD, and return rows."""
    milp_inputs = assemble_inputs_with_scenarios(flights, scenarios)
    arcs = build_sequencing_arcs(milp_inputs.flights, milp_inputs.aircraft)

    start = time.perf_counter()
    model, variables = build_milp_model(
        milp_inputs,
        arcs=arcs,
        name=f"AirRecover_{experiment_tag}_{condition}",
    )
    solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
    runtime = time.perf_counter() - start

    solution = extract_and_validate_solution(
        model, variables, milp_inputs, arcs, solve_result
    )
    evaluation = evaluate_milp_solution_common_usd(
        solution, milp_inputs.scenario_weights
    )

    difference = abs(
        evaluation.total_expected_cost_usd - solution["objective_usd"]
    )
    if difference > 0.01:
        raise AssertionError(
            f"Objective mismatch in {experiment_tag}/{condition}: ${difference:.4f}"
        )

    comparison_row = {
        "condition": condition,
        **extra_metadata,
        "solver_status": solution["solver_status"],
        "objective_usd": round(evaluation.total_expected_cost_usd, 4),
        "cancellation_cost_usd": round(evaluation.cancellation_cost_usd, 4),
        "expected_delay_cost_usd": round(evaluation.expected_delay_cost_usd, 4),
        "expected_excess_penalty_usd": round(
            evaluation.expected_excess_penalty_usd, 4
        ),
        "operated_flights": solution["operated_flights"],
        "cancelled_flights": solution["cancelled_flights"],
        "reassigned_flights": solution["reassigned_flights"],
        "expected_total_delay_min": round(
            evaluation.expected_total_delay_min, 4
        ),
        "expected_flights_over_60_min": round(
            evaluation.expected_flights_over_60_min, 4
        ),
        "runtime_sec": round(runtime, 4),
        "num_variables": len(model.variables()),
        "num_constraints": model.numConstraints(),
    }

    scenario_rows = [
        {
            "condition": condition,
            "scenario": scenario.name,
            "weight": float(scenario.weight),
            "initial_delays": {
                str(row["flight_id"]): float(row["initial_delay_minutes"])
                for _, row in scenario.flights.iterrows()
            },
        }
        for scenario in scenarios
    ]

    plan_rows = [
        {
            "condition": condition,
            "flight_id": row["flight_id"],
            "original_aircraft": row["original_aircraft"],
            "assigned_aircraft": row["assigned_aircraft"],
            "cancelled": bool(row["cancelled"]),
            "reassigned": (
                not bool(row["cancelled"])
                and row["assigned_aircraft"] != row["original_aircraft"]
            ),
        }
        for _, row in solution["recovery_plan"].iterrows()
    ]

    print(
        f"Status: {solution['solver_status']} | "
        f"Expected cost: ${evaluation.total_expected_cost_usd:,.2f} | "
        f"Cancelled: {solution['cancelled_flights']} | "
        f"Reassigned: {solution['reassigned_flights']}"
    )

    return comparison_row, scenario_rows, plan_rows


def run_experiment_6b() -> pd.DataFrame:
    """Task 6B: Disruption severity robustness (120, 240, 360 min F001 delay)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_flights = load_flights().copy()
    fixed_predictions = generate_fixed_ml_predictions(base_flights)

    comparison_rows, scenario_rows, plan_rows = [], [], []
    reference_weights = None

    for condition, f001_delay in SEVERITY_CONDITIONS.items():
        print(f"\n[6B] Running {condition} (F001 initial delay = {f001_delay}m)")
        flights = base_flights.copy()
        flights.loc[flights["flight_id"] == "F001", "initial_delay_minutes"] = (
            f001_delay
        )
        scenarios = build_network_scenarios(flights, fixed_predictions)

        weights = {s.name: float(s.weight) for s in scenarios}
        if reference_weights is None:
            reference_weights = weights
        elif weights != reference_weights:
            raise ValueError("Scenario weights changed during 6B severity sweep.")

        comp, scen, plan = solve_and_evaluate_condition(
            "6B",
            condition,
            flights,
            scenarios,
            {"f001_initial_delay_min": f001_delay},
        )
        comparison_rows.append(comp)
        scenario_rows.extend(scen)
        plan_rows.extend(plan)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(OUTPUT_DIR / "severity_comparison.csv", index=False)
    pd.DataFrame(scenario_rows).to_csv(
        OUTPUT_DIR / "severity_scenario_weights_and_profiles.csv", index=False
    )
    pd.DataFrame(plan_rows).to_csv(
        OUTPUT_DIR / "severity_recovery_plans.csv", index=False
    )
    print("\nTASK 6B COMPLETE")
    print(comparison_df.to_string(index=False))
    return comparison_df


def run_experiment_6c() -> pd.DataFrame:
    """Task 6C: Correlated disruptions (synthetic DFW weather common event)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    flights = load_flights().copy()
    flights.loc[flights["flight_id"] == "F001", "initial_delay_minutes"] = (
        F001_INITIAL_DELAY
    )
    fixed_predictions = generate_fixed_ml_predictions(flights)
    baseline_scenarios = build_network_scenarios(flights, fixed_predictions)

    comparison_rows, scenario_rows, plan_rows = [], [], []

    for condition, weather_prob in CORRELATED_CONDITIONS.items():
        print(
            f"\n[6C] Running {condition} (DFW weather prob = {weather_prob:.2f})"
        )
        scenarios = build_correlated_dfw_scenarios(
            flights, baseline_scenarios, weather_prob
        )
        comp, scen, plan = solve_and_evaluate_condition(
            "6C",
            condition,
            flights,
            scenarios,
            {
                "dfw_weather_probability": weather_prob,
                "dfw_weather_delay_min": (
                    DFW_WEATHER_DELAY_MINUTES if weather_prob > 0 else 0.0
                ),
            },
        )
        comparison_rows.append(comp)
        scenario_rows.extend(scen)
        plan_rows.extend(plan)

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(OUTPUT_DIR / "correlated_comparison.csv", index=False)
    pd.DataFrame(scenario_rows).to_csv(
        OUTPUT_DIR / "correlated_scenario_weights_and_profiles.csv", index=False
    )
    pd.DataFrame(plan_rows).to_csv(
        OUTPUT_DIR / "correlated_recovery_plans.csv", index=False
    )
    print("\nTASK 6C COMPLETE")
    print(comparison_df.to_string(index=False))
    return comparison_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Task 6 Scenario Robustness Experiments (6A, 6B, 6C)."
    )
    parser.add_argument(
        "--experiment",
        choices=["6a", "6b", "6c", "all"],
        default="all",
        help="Which experiment to run (default: all).",
    )
    args = parser.parse_args()

    if args.experiment in ("6a", "all"):
        run_experiment()
    if args.experiment in ("6b", "all"):
        run_experiment_6b()
    if args.experiment in ("6c", "all"):
        run_experiment_6c()


if __name__ == "__main__":
    main()
