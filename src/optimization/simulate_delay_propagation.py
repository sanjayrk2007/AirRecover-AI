from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "data/synthetic/operations"
OUTPUT_DIR = ROOT / "reports/level_4/propagation"


def main():
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")

    flights["scheduled_departure_utc"] = pd.to_datetime(
        flights["scheduled_departure_utc"], utc=True
    )
    flights["scheduled_arrival_utc"] = pd.to_datetime(
        flights["scheduled_arrival_utc"], utc=True
    )

    turnaround = aircraft.set_index(
        "aircraft_id"
    )["min_turnaround_min"].to_dict()

    flights = flights.sort_values(
        ["aircraft_id", "scheduled_departure_utc"]
    ).copy()

    flights["available_buffer_min"] = 0
    flights["propagated_departure_delay_min"] = 0
    flights["propagated_arrival_delay_min"] = 0

    for aircraft_id, indices in flights.groupby("aircraft_id").groups.items():
        previous_arrival_delay = 0
        previous_arrival_time = None

        for index in indices:
            flight = flights.loc[index]

            initial_delay = int(flight["initial_delay_minutes"])

            if previous_arrival_time is None:
                buffer = 0
                propagated_delay = initial_delay
            else:
                gap = (
                    flight["scheduled_departure_utc"]
                    - previous_arrival_time
                ).total_seconds() / 60

                buffer = max(
                    0,
                    gap - turnaround[aircraft_id]
                )

                propagated_delay = max(
                    0,
                    previous_arrival_delay - buffer,
                    initial_delay,
                )

            arrival_delay = propagated_delay

            flights.loc[index, "available_buffer_min"] = buffer
            flights.loc[
                index, "propagated_departure_delay_min"
            ] = propagated_delay
            flights.loc[
                index, "propagated_arrival_delay_min"
            ] = arrival_delay

            previous_arrival_delay = arrival_delay
            previous_arrival_time = flight["scheduled_arrival_utc"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "propagated_flights.csv"
    flights.to_csv(output_path, index=False)

    print("\nAIRCRAFT DELAY PROPAGATION")
    print(
        flights[
            [
                "flight_id",
                "aircraft_id",
                "origin",
                "destination",
                "initial_delay_minutes",
                "available_buffer_min",
                "propagated_departure_delay_min",
                "propagated_arrival_delay_min",
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")
    print(f"Total flights: {len(flights)}")
    print(
        "Initially disrupted flights:",
        int((flights["initial_delay_minutes"] > 0).sum())
    )
    print(
        "Flights with propagated delays:",
        int((flights["propagated_departure_delay_min"] > 0).sum())
    )
    print(
        "Total departure delay minutes:",
        int(flights["propagated_departure_delay_min"].sum())
    )
    print(
        "Maximum departure delay:",
        int(flights["propagated_departure_delay_min"].max()),
        "minutes"
    )

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
