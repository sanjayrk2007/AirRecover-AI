from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data/synthetic/operations"
OUTPUT_DIR = ROOT / "reports/level_4/recovery"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAFETY_MIN_TURNAROUND_MIN = 30

ACTION_CATALOG = {
    "none": {
        "turnaround_reduction_min": 0,
        "initial_delay_reduction_min": 0,
        "cost_inr": 0,
    },
    "rapid_turnaround_team": {
        "turnaround_reduction_min": 15,
        "initial_delay_reduction_min": 0,
        "cost_inr": 3000,
    },
    "accelerated_ground_handling": {
        "turnaround_reduction_min": 10,
        "initial_delay_reduction_min": 0,
        "cost_inr": 2000,
    },
    "initial_disruption_response": {
        "turnaround_reduction_min": 0,
        "initial_delay_reduction_min": 15,
        "cost_inr": 4000,
    },
}

MANUAL_RECOVERY_PLAN = {
    "F002": "rapid_turnaround_team",
    "F010": "accelerated_ground_handling",
    "F013": "initial_disruption_response",
}


def validate_network_and_constraints(flights: pd.DataFrame, aircraft: pd.DataFrame) -> None:
    """Validate rotation continuity, timestamps, and minimum safety turnaround."""
    if flights["flight_id"].duplicated().any():
        raise ValueError("Duplicate flight_id detected.")
    if not set(flights["aircraft_id"]).issubset(set(aircraft["aircraft_id"])):
        raise ValueError("Flights reference unknown aircraft_id.")
    if (flights["scheduled_arrival_utc"] <= flights["scheduled_departure_utc"]).any():
        raise ValueError("Invalid flight duration: arrival <= departure.")

    turnaround_map = aircraft.set_index("aircraft_id")["min_turnaround_min"].to_dict()
    for ac_id, rot in flights.sort_values(["aircraft_id", "scheduled_departure_utc"]).groupby("aircraft_id"):
        prev = None
        for _, cur in rot.iterrows():
            if prev is not None:
                if prev["destination"] != cur["origin"]:
                    raise ValueError(f"{ac_id}: airport continuity broken {prev['flight_id']}->{cur['flight_id']}")
                gap = (cur["scheduled_departure_utc"] - prev["scheduled_arrival_utc"]).total_seconds() / 60.0
                if gap < SAFETY_MIN_TURNAROUND_MIN:
                    raise ValueError(f"{ac_id}: gap {gap:.1f} < safety minimum {SAFETY_MIN_TURNAROUND_MIN}")
                if gap < turnaround_map[ac_id]:
                    raise ValueError(f"{ac_id}: gap {gap:.1f} < standard turnaround {turnaround_map[ac_id]}")
            prev = cur


def simulate_rotation(rotation: pd.DataFrame, standard_turnaround: int, plan: dict[str, str]) -> pd.DataFrame:
    """Simulate one aircraft rotation under a flight-level action plan."""
    prev_arr_delay = 0
    prev_arr_time = None
    rows = []

    for _, fl in rotation.iterrows():
        fid = fl["flight_id"]
        action_name = plan.get(fid, "none")
        if action_name not in ACTION_CATALOG:
            raise ValueError(f"Unknown action '{action_name}' for flight {fid}")
        action = ACTION_CATALOG[action_name]

        # Enforce operational feasibility
        if prev_arr_time is None and action["turnaround_reduction_min"] > 0:
            raise ValueError(f"Turnaround action '{action_name}' infeasible on first rotation leg {fid}")
        if int(fl["initial_delay_minutes"]) <= 0 and action["initial_delay_reduction_min"] > 0:
            raise ValueError(f"Initial disruption response infeasible on zero-delay flight {fid}")

        eff_turnaround = max(
            SAFETY_MIN_TURNAROUND_MIN,
            standard_turnaround - action["turnaround_reduction_min"],
        )
        init_delay = max(0, int(fl["initial_delay_minutes"]) - action["initial_delay_reduction_min"])

        if prev_arr_time is None:
            buffer_min = 0.0
            dep_delay = init_delay
        else:
            gap = (fl["scheduled_departure_utc"] - prev_arr_time).total_seconds() / 60.0
            buffer_min = max(0.0, gap - eff_turnaround)
            dep_delay = max(0, int(round(prev_arr_delay - buffer_min)), init_delay)

        # Simplifying assumption: arrival delay equals departure delay (zero en-route recovery).
        arr_delay = dep_delay

        rows.append({
            "flight_id": fid,
            "aircraft_id": fl["aircraft_id"],
            "initial_delay_minutes": int(fl["initial_delay_minutes"]),
            "initial_delay_after_action_min": init_delay,
            "action": action_name,
            "effective_turnaround_min": eff_turnaround if prev_arr_time is not None else 0,
            "available_buffer_min": buffer_min,
            "departure_delay_min": dep_delay,
            "arrival_delay_min": arr_delay,
            "action_cost_inr": action["cost_inr"],
        })

        prev_arr_delay = arr_delay
        prev_arr_time = fl["scheduled_arrival_utc"]

    return pd.DataFrame(rows)


def simulate_network(flights: pd.DataFrame, aircraft: pd.DataFrame, plan: dict[str, str]) -> pd.DataFrame:
    turnaround_map = aircraft.set_index("aircraft_id")["min_turnaround_min"].to_dict()
    sorted_flights = flights.sort_values(["aircraft_id", "scheduled_departure_utc"])
    parts = [
        simulate_rotation(rot, int(turnaround_map[ac_id]), plan)
        for ac_id, rot in sorted_flights.groupby("aircraft_id", sort=False)
    ]
    return pd.concat(parts, ignore_index=True)


def _feasible_actions_for_flight(is_first_leg: bool, initial_delay: int) -> list[str]:
    actions = ["none"]
    if not is_first_leg:
        actions.extend(["rapid_turnaround_team", "accelerated_ground_handling"])
    if initial_delay > 0:
        actions.append("initial_disruption_response")
    return actions


def optimize_recovery_exact(
    flights: pd.DataFrame,
    aircraft: pd.DataFrame,
    lambda_cost: float = 0.002,
    budget_inr: int | None = None,
) -> tuple[dict[str, str], pd.DataFrame]:
    """
    Exact optimizer over per-aircraft rotations.
    Minimizes: sum(propagated_departure_delay_min) + lambda_cost * total_cost_inr
    subject to optional total budget_inr and turnaround safety constraints.
    """
    validate_network_and_constraints(flights, aircraft)
    turnaround_map = aircraft.set_index("aircraft_id")["min_turnaround_min"].to_dict()
    sorted_flights = flights.sort_values(["aircraft_id", "scheduled_departure_utc"])

    # Compute Pareto-optimal (cost, delay) plans per aircraft rotation
    per_aircraft_pareto = []
    for ac_id, rot in sorted_flights.groupby("aircraft_id", sort=False):
        rot_flights = list(rot.itertuples(index=False))
        action_spaces = [
            _feasible_actions_for_flight(i == 0, int(fl.initial_delay_minutes))
            for i, fl in enumerate(rot_flights)
        ]

        candidates = []
        for combo in product(*action_spaces):
            plan = {fl.flight_id: act for fl, act in zip(rot_flights, combo)}
            sim = simulate_rotation(rot, int(turnaround_map[ac_id]), plan)
            delay = int(sim["departure_delay_min"].sum())
            cost = int(sim["action_cost_inr"].sum())
            candidates.append((cost, delay, plan))

        # Keep only non-dominated (cost, delay) points for this aircraft
        candidates.sort(key=lambda x: (x[0], x[1]))
        pareto = []
        best_delay = float("inf")
        for cost, delay, plan in candidates:
            if delay < best_delay:
                pareto.append((cost, delay, plan))
                best_delay = delay
        per_aircraft_pareto.append(pareto)

    best_obj = float("inf")
    best_plan: dict[str, str] = {}

    for combo in product(*per_aircraft_pareto):
        total_cost = sum(c for c, _, _ in combo)
        if budget_inr is not None and total_cost > budget_inr:
            continue
        total_delay = sum(d for _, d, _ in combo)
        obj = total_delay + lambda_cost * total_cost
        if obj < best_obj:
            best_obj = obj
            merged = {}
            for _, _, p in combo:
                merged.update(p)
            best_plan = {k: v for k, v in merged.items() if v != "none"}

    best_sim = simulate_network(flights, aircraft, best_plan)
    return best_plan, best_sim


def summarize_plan(name: str, baseline_sim: pd.DataFrame, plan_sim: pd.DataFrame) -> dict:
    base_delay = int(baseline_sim["departure_delay_min"].sum())
    rec_delay = int(plan_sim["departure_delay_min"].sum())
    saved = base_delay - rec_delay
    cost = int(plan_sim["action_cost_inr"].sum())
    n_actions = int((plan_sim["action"] != "none").sum())
    return {
        "plan": name,
        "baseline_delay_min": base_delay,
        "recovered_delay_min": rec_delay,
        "delay_saved_min": saved,
        "delay_reduction_pct": (saved / base_delay * 100.0) if base_delay else 0.0,
        "actions_selected": n_actions,
        "total_cost_inr": cost,
        "cost_per_min_saved_inr": (cost / saved) if saved > 0 else np.nan,
        "flights_delayed": int((plan_sim["departure_delay_min"] > 0).sum()),
    }


def optimize_expected_under_ml_scenarios(
    flights: pd.DataFrame,
    aircraft: pd.DataFrame,
    ml_predictions: pd.DataFrame,
    lambda_cost: float = 0.002,
    budget_inr: int | None = None,
) -> dict:
    """
    Demonstrate ML-to-OR integration using delay probabilities to scale
    explicit 15-, 30-, and 60-minute disruption-impact assumptions.

    Scenario weights and impact durations are illustrative assumptions,
    not empirically learned probabilities or predicted delay durations.
    """
    required_columns = {
        "flight_id",
        "delay_probability",
        "cancellation_probability",
    }
    missing_columns = required_columns - set(ml_predictions.columns)
    if missing_columns:
        raise ValueError(
            f"ML predictions missing required columns: {sorted(missing_columns)}"
        )

    if flights["flight_id"].isna().any():
        raise ValueError("Recovery flights contain null flight_id values.")
    if ml_predictions["flight_id"].isna().any():
        raise ValueError("ML predictions contain null flight_id values.")

    flight_ids = flights["flight_id"].astype(str)
    prediction_ids = ml_predictions["flight_id"].astype(str)

    if flight_ids.duplicated().any():
        raise ValueError("Recovery flights contain duplicate flight_id values.")
    if prediction_ids.duplicated().any():
        raise ValueError("ML predictions contain duplicate flight_id values.")

    expected_ids = set(flight_ids)
    supplied_ids = set(prediction_ids)
    missing_ids = expected_ids - supplied_ids
    unexpected_ids = supplied_ids - expected_ids

    if missing_ids or unexpected_ids:
        raise ValueError(
            "ML prediction coverage mismatch. "
            f"Missing predictions: {sorted(missing_ids)}; "
            f"unexpected predictions: {sorted(unexpected_ids)}"
        )

    predictions = ml_predictions.copy()
    predictions["flight_id"] = prediction_ids

    for column in ("delay_probability", "cancellation_probability"):
        try:
            values = pd.to_numeric(predictions[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric values in {column}.") from exc

        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values found in {column}.")
        if not values.between(0.0, 1.0).all():
            raise ValueError(f"{column} must contain probabilities in [0, 1].")

        predictions[column] = values

    # Align predictions explicitly to the recovery network's flight order.
    predictions = predictions.set_index("flight_id").loc[flight_ids].reset_index()
    delay_probabilities = predictions["delay_probability"].to_numpy(dtype=float)

    # Cancellation probability is validated but deliberately not used to
    # create delay minutes or trigger cancellation actions.
    scenario_definitions = [
        ("nominal_15min", 0.50, 15),
        ("moderate_30min", 0.35, 30),
        ("stress_60min", 0.15, 60),
    ]

    scenarios = []
    scenario_plans = []

    for scenario_name, weight, assumed_impact_min in scenario_definitions:
        scenario_flights = flights.copy()

        # Probability scales an explicit duration assumption. This is an
        # expected-impact approximation, not a per-flight duration forecast.
        expected_impact = np.floor(
            delay_probabilities * assumed_impact_min + 0.5
        ).astype(int)

        scenario_flights["initial_delay_minutes"] = np.maximum(
            scenario_flights["initial_delay_minutes"].to_numpy(dtype=int),
            expected_impact,
        )

        scenarios.append((weight, scenario_flights))

        scenario_plan, _ = optimize_recovery_exact(
            scenario_flights,
            aircraft,
            lambda_cost=lambda_cost,
            budget_inr=budget_inr,
        )
        scenario_plans.append(scenario_plan)

    # Evaluate plans from all three scenarios, plus the existing manual and
    # no-intervention baselines, across the same weighted scenario set.
    candidates = scenario_plans + [MANUAL_RECOVERY_PLAN, {}]

    best_obj = float("inf")
    best_plan = {}
    best_exp_delay = 0.0
    best_cost = 0

    for candidate in candidates:
        expected_delay = 0.0
        feasible = True

        for weight, scenario_flights in scenarios:
            try:
                simulation = simulate_network(
                    scenario_flights, aircraft, candidate
                )
            except ValueError:
                feasible = False
                break

            expected_delay += (
                weight * float(simulation["departure_delay_min"].sum())
            )

        if not feasible:
            continue

        # Action costs depend on the plan, not the disruption scenario.
        cost = sum(
            ACTION_CATALOG[action]["cost_inr"]
            for action in candidate.values()
        )

        if budget_inr is not None and cost > budget_inr:
            continue

        objective = expected_delay + lambda_cost * cost
        if objective < best_obj:
            best_obj = objective
            best_plan = candidate
            best_exp_delay = expected_delay
            best_cost = cost

    if best_obj == float("inf"):
        raise ValueError("No feasible recovery plan satisfies the supplied budget.")

    return {
        "selected_plan": best_plan,
        "expected_propagated_delay_min": round(best_exp_delay, 2),
        "total_cost_inr": best_cost,
        "objective_value": round(best_obj, 2),
        "scenario_assumptions": [
            {
                "name": name,
                "weight": weight,
                "assumed_disruption_impact_min": duration,
            }
            for name, weight, duration in scenario_definitions
        ],
        "cancellation_probability_used_for_optimization": False,
        "regression_severity_used_for_optimization": False,
    }


def main():
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)

    validate_network_and_constraints(flights, aircraft)

    no_int_sim = simulate_network(flights, aircraft, {})
    manual_sim = simulate_network(flights, aircraft, MANUAL_RECOVERY_PLAN)
    opt_plan, opt_sim = optimize_recovery_exact(flights, aircraft, lambda_cost=0.002)

    comparison = pd.DataFrame([
        summarize_plan("no_intervention", no_int_sim, no_int_sim),
        summarize_plan("manual_plan", no_int_sim, manual_sim),
        summarize_plan("exact_optimizer_lambda_0.002", no_int_sim, opt_sim),
    ])
    comparison.to_csv(OUTPUT_DIR / "optimizer_comparison.csv", index=False)
    opt_sim.to_csv(OUTPUT_DIR / "optimized_recovery_schedule.csv", index=False)

    print("\n=== RECOVERY PLAN COMPARISON ===")
    print(comparison.round(2).to_string(index=False))
    print(f"\nOptimized plan actions: {opt_plan}")

    # Sensitivity analysis across lambda_cost
    sens_rows = []
    for lam in [0.0005, 0.001, 0.002, 0.005, 0.01]:
        p, s = optimize_recovery_exact(flights, aircraft, lambda_cost=lam)
        row = summarize_plan(f"lambda_{lam}", no_int_sim, s)
        row["lambda_cost"] = lam
        row["selected_plan"] = str(p)
        sens_rows.append(row)
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUTPUT_DIR / "optimizer_sensitivity.csv", index=False)
    print("\n=== LAMBDA SENSITIVITY ANALYSIS ===")
    print(sens_df[["lambda_cost", "recovered_delay_min", "delay_saved_min", "actions_selected", "total_cost_inr", "cost_per_min_saved_inr"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
