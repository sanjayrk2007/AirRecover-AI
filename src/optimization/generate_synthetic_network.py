
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data/synthetic/operations"

AIRCRAFT = [
    {"aircraft_id": "AC001", "aircraft_type": "A320", "home_base": "DFW", "min_turnaround_min": 45},
    {"aircraft_id": "AC002", "aircraft_type": "B737", "home_base": "ORD", "min_turnaround_min": 45},
    {"aircraft_id": "AC003", "aircraft_type": "A320", "home_base": "CLT", "min_turnaround_min": 45},
    {"aircraft_id": "AC004", "aircraft_type": "B737", "home_base": "MIA", "min_turnaround_min": 45},
]

# All timestamps are UTC.
# Each aircraft follows a continuous airport-to-airport rotation.
FLIGHTS = [
    # AC001
    ("F001", "AC001", "DFW", "ORD", "2026-06-15 08:00", "2026-06-15 10:30"),
    ("F002", "AC001", "ORD", "CLT", "2026-06-15 11:30", "2026-06-15 14:00"),
    ("F003", "AC001", "CLT", "MIA", "2026-06-15 15:00", "2026-06-15 17:15"),
    ("F004", "AC001", "MIA", "DFW", "2026-06-15 18:15", "2026-06-15 20:45"),

    # AC002
    ("F005", "AC002", "ORD", "DFW", "2026-06-15 08:15", "2026-06-15 10:45"),
    ("F006", "AC002", "DFW", "MIA", "2026-06-15 11:45", "2026-06-15 14:30"),
    ("F007", "AC002", "MIA", "CLT", "2026-06-15 15:30", "2026-06-15 17:45"),
    ("F008", "AC002", "CLT", "ORD", "2026-06-15 18:45", "2026-06-15 21:15"),

    # AC003
    ("F009", "AC003", "CLT", "ATL", "2026-06-15 08:30", "2026-06-15 09:45"),
    ("F010", "AC003", "ATL", "DFW", "2026-06-15 10:45", "2026-06-15 13:00"),
    ("F011", "AC003", "DFW", "ORD", "2026-06-15 14:00", "2026-06-15 16:30"),
    ("F012", "AC003", "ORD", "CLT", "2026-06-15 17:30", "2026-06-15 20:00"),

    # AC004
    ("F013", "AC004", "MIA", "ATL", "2026-06-15 08:45", "2026-06-15 10:30"),
    ("F014", "AC004", "ATL", "CLT", "2026-06-15 11:30", "2026-06-15 13:00"),
    ("F015", "AC004", "CLT", "DFW", "2026-06-15 14:00", "2026-06-15 16:45"),
    ("F016", "AC004", "DFW", "MIA", "2026-06-15 17:45", "2026-06-15 20:30"),
]


def validate_network(aircraft_df, flights_df):
    errors = []

    if flights_df["flight_id"].duplicated().any():
        errors.append("Duplicate flight IDs found.")

    known_aircraft = set(aircraft_df["aircraft_id"])
    assigned_aircraft = set(flights_df["aircraft_id"])

    if not assigned_aircraft.issubset(known_aircraft):
        errors.append("Flights reference unknown aircraft.")

    if (flights_df["scheduled_arrival_utc"] <=
            flights_df["scheduled_departure_utc"]).any():
        errors.append("Invalid flight duration found.")

    turnaround = aircraft_df.set_index(
        "aircraft_id"
    )["min_turnaround_min"].to_dict()

    for aircraft_id, rotation in flights_df.groupby("aircraft_id"):
        rotation = rotation.sort_values("scheduled_departure_utc")
        previous = None

        for _, current in rotation.iterrows():
            if previous is not None:
                if previous["destination"] != current["origin"]:
                    errors.append(
                        f"{aircraft_id}: airport continuity broken between "
                        f"{previous['flight_id']} and {current['flight_id']}."
                    )

                gap = (
                    current["scheduled_departure_utc"]
                    - previous["scheduled_arrival_utc"]
                ).total_seconds() / 60

                required = turnaround[aircraft_id]

                if gap < required:
                    errors.append(
                        f"{aircraft_id}: insufficient turnaround before "
                        f"{current['flight_id']}: {gap:.0f} minutes."
                    )

            previous = current

    if errors:
        raise ValueError("\n".join(errors))

    print("All network validation checks passed.")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    aircraft_df = pd.DataFrame(AIRCRAFT)

    flights_df = pd.DataFrame(
        FLIGHTS,
        columns=[
            "flight_id",
            "aircraft_id",
            "origin",
            "destination",
            "scheduled_departure_utc",
            "scheduled_arrival_utc",
        ],
    )

    for column in [
        "scheduled_departure_utc",
        "scheduled_arrival_utc",
    ]:
        flights_df[column] = pd.to_datetime(flights_df[column], utc=True)

    # Initial disruption scenarios for the first flight of each rotation.
    # These are synthetic observed disruptions, NOT ML predictions.
    initial_delays = {
        "F001": 35,
        "F005": 0,
        "F009": 55,
        "F013": 20,
    }

    flights_df["initial_delay_minutes"] = (
        flights_df["flight_id"].map(initial_delays).fillna(0).astype(int)
    )

    flights_df["disruption_source"] = flights_df[
        "initial_delay_minutes"
    ].apply(lambda x: "synthetic_initial_disruption" if x > 0 else "none")

    validate_network(aircraft_df, flights_df)

    aircraft_df.to_csv(OUTPUT_DIR / "aircraft.csv", index=False)
    flights_df.to_csv(OUTPUT_DIR / "flights.csv", index=False)

    print("\nSYNTHETIC AIRLINE NETWORK")
    print(f"Aircraft: {len(aircraft_df)}")
    print(f"Flights: {len(flights_df)}")
    print(f"Rotations: {flights_df['aircraft_id'].nunique()}")

    print("\nAIRCRAFT ROTATIONS")
    for aircraft_id, rotation in flights_df.groupby("aircraft_id"):
        rotation = rotation.sort_values("scheduled_departure_utc")
        route = " -> ".join(
            [rotation.iloc[0]["origin"]]
            + rotation["destination"].tolist()
        )
        print(f"{aircraft_id}: {route}")

    print(f"\nSaved files to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
