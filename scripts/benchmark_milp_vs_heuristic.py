"""Fair, reproducible benchmark comparing MILP v1.0 vs Heuristic recovery optimizer.

Usage:
    .venv/bin/python scripts/benchmark_milp_vs_heuristic.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ml.inference import DisruptionPredictor
from src.optimization.common_objective_evaluator import (
    evaluate_common_usd_objective,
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
from src.optimization.optimize_recovery import (
    optimize_expected_under_ml_scenarios,
    simulate_network,
    validate_network_and_constraints,
)
from src.optimization.scenario_framework import build_network_scenarios

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "sample_or_demo_flights.csv"
OUTPUT_DIR = REPO_ROOT / "reports" / "level_4" / "milp_vs_heuristic"

BENCHMARK_CASES = [
    ("baseline", 35),
    ("moderate", 120),
    ("severe", 240),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_fixed_ml_predictions(flights: pd.DataFrame, fixture_path: Path = FIXTURE_PATH) -> pd.DataFrame:
    sample = pd.read_csv(fixture_path)
    if len(sample) < len(flights):
        raise ValueError(
            f"Fixture {fixture_path} has {len(sample)} rows, fewer than {len(flights)} flights."
        )
    sample = sample.iloc[: len(flights)].copy()
    predictor = DisruptionPredictor()
    raw_preds = predictor.predict_batch(sample)
    rows = []
    for fid, pred in zip(flights["flight_id"].astype(str), raw_preds):
        rows.append(
            {
                "flight_id": fid,
                "delay_probability": float(pred["delay_probability"]),
                "delay_severity_minutes": float(pred["delay_severity_minutes"]),
                "cancellation_probability": float(pred["cancellation_probability"]),
            }
        )
    return pd.DataFrame(rows)


def assemble_milp_inputs_for_flights(flights: pd.DataFrame, ml_predictions: pd.DataFrame) -> MilpInputs:
    """Assemble MilpInputs from an in-memory flights DataFrame without touching disk."""
    aircraft = load_aircraft()
    flight_params = load_milp_flight_params()
    aircraft_params = load_milp_aircraft_params()
    model_params = load_milp_model_params()

    validate_operating_date(flights)
    validate_utc_timestamps(flights, ["scheduled_departure_utc", "scheduled_arrival_utc"])
    validate_aircraft_params(aircraft, aircraft_params)
    validate_flight_params(flights, flight_params, aircraft)
    validate_model_params(model_params)
    validate_penalty_ordering(flight_params, model_params)
    validate_initial_location_consistency(aircraft, flights)

    a_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    validate_compatibility_matrix(a_ik, flights, aircraft)
    g_ik = build_initial_location_indicator(flights, aircraft)
    init_avail_m = build_initial_availability_big_m_matrix(flights, aircraft_params)

    scenarios = build_network_scenarios(flights, ml_predictions)
    retained_scenarios = validate_and_filter_scenarios(scenarios)
    b_i_omega = extract_b_i_omega(retained_scenarios)
    weights = scenario_weights(retained_scenarios)

    obj_ub = compute_objective_upper_bound(flight_params)
    delay_ub = compute_objective_delay_upper_bounds(
        flight_params, retained_scenarios, objective_upper_bound_usd=obj_ub
    )

    return MilpInputs(
        flights=flights,
        aircraft=aircraft,
        flight_params=flight_params,
        aircraft_params=aircraft_params,
        model_params=model_params,
        compatibility_matrix=a_ik,
        initial_location_indicator=g_ik,
        initial_availability_big_m=init_avail_m,
        objective_upper_bound_usd=obj_ub,
        delay_upper_bound_min=delay_ub,
        b_i_omega=b_i_omega,
        scenario_weights=weights,
    )


def run_benchmark() -> dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base_flights = load_flights()
    aircraft = load_aircraft()
    ml_df = generate_fixed_ml_predictions(base_flights)

    comparison_rows = []
    scenario_rows = []
    plan_rows = []
    case_details = {}

    for case_name, f001_delay in BENCHMARK_CASES:
        flights_case = base_flights.copy()
        flights_case.loc[flights_case["flight_id"] == "F001", "initial_delay_minutes"] = f001_delay

        # Build shared scenarios once and verify
        scenarios = build_network_scenarios(flights_case, ml_df)
        scen_weights = {s.name: float(s.weight) for s in scenarios}

        # --- 1. MILP ---
        milp_inputs = assemble_milp_inputs_for_flights(flights_case, ml_df)
        assert list(milp_inputs.scenario_weights.keys()) == list(scen_weights.keys()), (
            "MILP scenario names mismatch shared scenarios"
        )
        for s_name, w in scen_weights.items():
            assert abs(milp_inputs.scenario_weights[s_name] - w) < 1e-8

        arcs = build_sequencing_arcs(milp_inputs.flights, milp_inputs.aircraft)
        t0 = time.perf_counter()
        model, variables = build_milp_model(
            milp_inputs, arcs=arcs, name=f"AirRecover_MILP_{case_name}"
        )
        solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
        milp_runtime = time.perf_counter() - t0
        milp_sol = extract_and_validate_solution(
            model, variables, milp_inputs, arcs, solve_result
        )
        milp_eval = evaluate_milp_solution_common_usd(milp_sol, milp_inputs.scenario_weights)

        # Reconcile common evaluator with MILP reported objective
        if abs(milp_eval.total_expected_cost_usd - milp_sol["objective_usd"]) > 1e-2:
            raise AssertionError(
                f"MILP objective mismatch in {case_name}: "
                f"eval={milp_eval.total_expected_cost_usd:.4f} vs sol={milp_sol['objective_usd']:.4f}"
            )

        # --- 2. HEURISTIC ---
        validate_network_and_constraints(flights_case, aircraft)
        t0 = time.perf_counter()
        heur_res = optimize_expected_under_ml_scenarios(flights_case, aircraft, ml_df)
        heur_runtime = time.perf_counter() - t0

        heur_plan: dict[str, str] = heur_res["selected_plan"]
        heur_scen_delays: dict[str, dict[str, float]] = {}
        for s in scenarios:
            sim_df = simulate_network(s.flights, aircraft, heur_plan)
            heur_scen_delays[s.name] = dict(
                zip(sim_df["flight_id"].astype(str), sim_df["departure_delay_min"].astype(float))
            )

        heur_eval = evaluate_common_usd_objective(
            flight_ids=flights_case["flight_id"].astype(str).tolist(),
            cancelled_by_flight={fid: False for fid in flights_case["flight_id"].astype(str)},
            scenario_weights=scen_weights,
            scenario_delays_min=heur_scen_delays,
        )

        # Record comparison rows
        comparison_rows.append(
            {
                "case": case_name,
                "f001_initial_delay_min": f001_delay,
                "optimizer": "MILP",
                "status_or_feasibility": milp_sol["solver_status"],
                "common_expected_usd": round(milp_eval.total_expected_cost_usd, 4),
                "cancellation_cost_usd": round(milp_eval.cancellation_cost_usd, 4),
                "expected_delay_cost_usd": round(milp_eval.expected_delay_cost_usd, 4),
                "expected_excess_penalty_usd": round(milp_eval.expected_excess_penalty_usd, 4),
                "heuristic_action_cost_inr": 0,
                "operated_flights": milp_sol["operated_flights"],
                "cancelled_flights": milp_sol["cancelled_flights"],
                "reassigned_flights": milp_sol["reassigned_flights"],
                "expected_total_delay_min": round(milp_eval.expected_total_delay_min, 4),
                "expected_flights_over_60_min": round(milp_eval.expected_flights_over_60_min, 4),
                "runtime_sec": round(milp_runtime, 4),
                "num_variables": len(model.variables()),
                "num_constraints": model.numConstraints(),
                "notes": "C1-C10 validated; Optimal",
            }
        )
        comparison_rows.append(
            {
                "case": case_name,
                "f001_initial_delay_min": f001_delay,
                "optimizer": "Heuristic",
                "status_or_feasibility": "Feasible (static rotation)",
                "common_expected_usd": round(heur_eval.total_expected_cost_usd, 4),
                "cancellation_cost_usd": 0.0,
                "expected_delay_cost_usd": round(heur_eval.expected_delay_cost_usd, 4),
                "expected_excess_penalty_usd": round(heur_eval.expected_excess_penalty_usd, 4),
                "heuristic_action_cost_inr": int(heur_res["total_cost_inr"]),
                "operated_flights": len(flights_case),
                "cancelled_flights": 0,
                "reassigned_flights": 0,
                "expected_total_delay_min": round(heur_eval.expected_total_delay_min, 4),
                "expected_flights_over_60_min": round(heur_eval.expected_flights_over_60_min, 4),
                "runtime_sec": round(heur_runtime, 4),
                "num_variables": None,
                "num_constraints": None,
                "notes": f"selected={heur_res['selected_plan_source']}",
            }
        )

        # Scenario-level rows
        for opt_name, eval_res in [("MILP", milp_eval), ("Heuristic", heur_eval)]:
            df_s = eval_res.per_scenario_df.copy()
            df_s.insert(0, "optimizer", opt_name)
            df_s.insert(0, "f001_initial_delay_min", f001_delay)
            df_s.insert(0, "case", case_name)
            scenario_rows.append(df_s)

        # Recovery plan rows
        milp_plan_df = milp_sol["recovery_plan"].copy()
        for _, r in milp_plan_df.iterrows():
            fid = str(r["flight_id"])
            plan_rows.append(
                {
                    "case": case_name,
                    "f001_initial_delay_min": f001_delay,
                    "flight_id": fid,
                    "original_aircraft": r["original_aircraft"],
                    "milp_assigned_aircraft": r["assigned_aircraft"],
                    "milp_cancelled": bool(r["cancelled"]),
                    "milp_reassigned": (
                        not bool(r["cancelled"])
                        and r["assigned_aircraft"] != r["original_aircraft"]
                    ),
                    "heuristic_action": heur_plan.get(fid, "none"),
                }
            )

        case_details[case_name] = {
            "f001_delay": f001_delay,
            "scenarios": [{"name": s.name, "weight": s.weight} for s in scenarios],
            "milp_eval": milp_eval,
            "heur_eval": heur_eval,
            "heur_res": heur_res,
            "milp_sol": milp_sol,
            "milp_runtime": milp_runtime,
            "heur_runtime": heur_runtime,
        }

    comp_df = pd.DataFrame(comparison_rows)
    scen_df = pd.concat(scenario_rows, ignore_index=True)
    plans_df = pd.DataFrame(plan_rows)

    comp_df.to_csv(OUTPUT_DIR / "milp_vs_heuristic_comparison.csv", index=False)
    scen_df.to_csv(OUTPUT_DIR / "milp_vs_heuristic_scenario_results.csv", index=False)
    plans_df.to_csv(OUTPUT_DIR / "milp_vs_heuristic_recovery_plans.csv", index=False)

    print("Benchmark complete. Summary:")
    print(
        comp_df[
            [
                "case",
                "optimizer",
                "common_expected_usd",
                "cancelled_flights",
                "reassigned_flights",
                "expected_total_delay_min",
                "heuristic_action_cost_inr",
                "runtime_sec",
            ]
        ].to_string(index=False)
    )
    return case_details


if __name__ == "__main__":
    run_benchmark()
