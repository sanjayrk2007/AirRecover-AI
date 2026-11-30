from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data/synthetic/operations"
OUTPUT_DIR = ROOT / "reports/level_4/recovery"

# Synthetic operational assumptions.
SAFETY_MIN_TURNAROUND_MIN = 30

ACTION_CATALOG = {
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

# Manually selected actions for our first experiment.
# These are NOT optimizer decisions yet.
RECOVERY_PLAN = {
    "F002": "rapid_turnaround_team",
    "F010": "accelerated_ground_handling",
    "F013": "initial_disruption_response",
}


def simulate_scenario(flights, aircraft, recovery_plan):
    """Simulate delay propagation with an optional recovery plan."""

    turnaround = aircraft.set_index(
        "aircraft_id"
    )["min_turnaround_min"].to_dict()

    results = []

    flights = flights.sort_values(
        ["aircraft_id", "scheduled_departure_utc"]
    )

    for aircraft_id, rotation in flights.groupby("aircraft_id", sort=False):
        previous_arrival_delay = 0
        previous_arrival_time = None

        standard_turnaround = turnaround[aircraft_id]

        for _, flight in rotation.iterrows():
            flight_id = flight["flight_id"]

            action_name = recovery_plan.get(flight_id)
            action = ACTION_CATALOG.get(action_name, {})

            turnaround_reduction = action.get(
                "turnaround_reduction_min", 0
            )
            initial_delay_reduction = action.get(
                "initial_delay_reduction_min", 0
            )
            action_cost = action.get("cost_inr", 0)

            effective_turnaround = max(
                SAFETY_MIN_TURNAROUND_MIN,
                standard_turnaround - turnaround_reduction,
            )

            initial_delay = max(
                0,
                int(flight["initial_delay_minutes"])
                - initial_delay_reduction,
            )

            if previous_arrival_time is None:
                available_buffer = 0
                departure_delay = initial_delay
            else:
                scheduled_gap = (
                    flight["scheduled_departure_utc"]
                    - previous_arrival_time
                ).total_seconds() / 60

                available_buffer = max(
                    0,
                    scheduled_gap - effective_turnaround,
                )

                departure_delay = max(
                    0,
                    previous_arrival_delay - available_buffer,
                    initial_delay,
                )

            # Simplification for this experiment:
            # arrival delay equals departure delay.
            arrival_delay = departure_delay

            results.append({
                "flight_id": flight_id,
                "aircraft_id": aircraft_id,
                "initial_delay_after_action_min": initial_delay,
                "action": action_name or "none",
                "effective_turnaround_min": (
                    effective_turnaround
                    if previous_arrival_time is not None
                    else 0
                ),
                "available_buffer_min": available_buffer,
                "departure_delay_min": departure_delay,
                "arrival_delay_min": arrival_delay,
                "action_cost_inr": action_cost,
            })

            previous_arrival_delay = arrival_delay
            previous_arrival_time = flight["scheduled_arrival_utc"]

    return pd.DataFrame(results)


def main():
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")

    for column in [
        "scheduled_departure_utc",
        "scheduled_arrival_utc",
    ]:
        flights[column] = pd.to_datetime(
            flights[column], utc=True
        )

    unknown_flights = set(RECOVERY_PLAN) - set(flights["flight_id"])

    if unknown_flights:
        raise ValueError(
            f"Recovery plan references unknown flights: {unknown_flights}"
        )

    unknown_actions = (
        set(RECOVERY_PLAN.values()) - set(ACTION_CATALOG)
    )

    if unknown_actions:
        raise ValueError(
            f"Unknown recovery actions: {unknown_actions}"
        )

    baseline = simulate_scenario(flights, aircraft, {})
    recovery = simulate_scenario(
        flights, aircraft, RECOVERY_PLAN
    )

    comparison = baseline.merge(
        recovery,
        on=["flight_id", "aircraft_id"],
        suffixes=("_baseline", "_recovery"),
    )

    comparison["delay_saved_min"] = (
        comparison["departure_delay_min_baseline"]
        - comparison["departure_delay_min_recovery"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        OUTPUT_DIR / "recovery_comparison.csv",
        index=False,
    )

    baseline_total = baseline["departure_delay_min"].sum()
    recovery_total = recovery["departure_delay_min"].sum()

    total_saved = baseline_total - recovery_total
    total_action_cost = recovery["action_cost_inr"].sum()

    print("\nRECOVERY ACTION SIMULATION")

    print(
        comparison[
            [
                "flight_id",
                "aircraft_id",
                "departure_delay_min_baseline",
                "action_recovery",
                "departure_delay_min_recovery",
                "delay_saved_min",
                "action_cost_inr_recovery",
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")
    print(f"Baseline departure delay: {baseline_total} minutes")
    print(f"Recovery departure delay: {recovery_total} minutes")
    print(f"Total delay saved: {total_saved} minutes")
    print(f"Total intervention cost: ₹{total_action_cost:,}")

    print(
        f"Delay reduction: "
        f"{(total_saved / baseline_total * 100):.2f}%"
        if baseline_total else "No baseline delay."
    )

    print(f"\nSaved to: {OUTPUT_DIR / 'recovery_comparison.csv'}")


if __name__ == "__main__":
    main()
