
import random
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


# ---------------------------------------------------------------------------
# Task 8: scalability analysis -- synthetic network generator
# ---------------------------------------------------------------------------
# Everything above this point (AIRCRAFT, FLIGHTS, validate_network, main) is
# the ORIGINAL 16-flight / 4-aircraft operational network and is completely
# UNCHANGED -- it remains the structural reference the generator below
# follows (continuous airport-to-airport rotations, alternating A320/B737
# fleet types, a fixed turnaround buffer comfortably above
# min_turnaround_min, unique IDs, a single operating date). The generator
# below is purely additive: it builds LARGER in-memory synthetic networks
# for scripts/run_scalability_analysis.py and never reads, writes, or
# otherwise touches AIRCRAFT/FLIGHTS or any file on disk.

SCALED_AIRPORT_POOL = [
    "DFW", "ORD", "CLT", "MIA", "ATL", "PHX", "DEN", "SEA",
    "BOS", "LAX", "SFO", "JFK", "IAH", "MSP", "DTW", "PHL",
]

SCALED_LEGS_PER_AIRCRAFT = 4
SCALED_LEG_DURATIONS_MIN = [150, 150, 135, 150]  # same pattern for every rotation/config
SCALED_TURNAROUND_BUFFER_MIN = 60  # scheduled gap between consecutive legs; > min_turnaround_min
SCALED_MIN_TURNAROUND_MIN = 45  # identical to the baseline network's min_turnaround_min
SCALED_PREP_TIME_MIN = 30  # identical to the baseline network's milp_aircraft_params prep_time_min
SCALED_START_BASE_MIN = 8 * 60  # 08:00 UTC, same start-of-day as the baseline network
SCALED_STAGGER_MODULUS = 20  # minutes; bounded so every generated schedule fits in one UTC day
SCALED_OPERATING_DATE = "2026-06-15"  # MUST match milp_inputs.EXPECTED_OPERATING_DATE
SCALED_DEFAULT_SEED = 42

# Illustrative MILP cost/threshold parameters -- IDENTICAL in value to
# data/synthetic/operations/{milp_flight_params.csv,milp_model_params.json}
# (Milestone 1 defaults, see milp_inputs.py module docstring). Task 8 varies
# ONLY network size; cost assumptions are reused unchanged across every
# configuration so growth effects are never confounded with cost changes.
SCALED_MAX_PERMITTED_DELAY_MIN = 60
SCALED_CANCELLATION_COST_USD = 600.00
SCALED_DELAY_COST_PER_MIN_USD = 1.20
SCALED_EXCESS_DELAY_PENALTY_PER_MIN_USD = 6.00


def _scaled_minutes_to_timestamp(minutes_from_midnight: int) -> str:
    """Convert integer minutes-from-midnight on SCALED_OPERATING_DATE to the
    "YYYY-MM-DD HH:MM" string format used by the baseline FLIGHTS table."""
    if minutes_from_midnight < 0 or minutes_from_midnight >= 24 * 60:
        raise ValueError(
            f"Generated schedule falls outside the single operating day "
            f"({minutes_from_midnight} minutes from midnight on "
            f"{SCALED_OPERATING_DATE}); reduce fleet size, stagger, or leg "
            "durations."
        )
    hours, minutes = divmod(minutes_from_midnight, 60)
    return f"{SCALED_OPERATING_DATE} {hours:02d}:{minutes:02d}"


def generate_scaled_network(
    num_flights: int,
    num_aircraft: int,
    seed: int = SCALED_DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a larger synthetic airline network for Task 8 scalability
    analysis, deterministic given `seed`.

    Follows the SAME structural conventions as the baseline 16-flight /
    4-aircraft network above (AIRCRAFT / FLIGHTS), used here as the
    structural reference:
      - Each aircraft flies a continuous, closed rotation of
        SCALED_LEGS_PER_AIRCRAFT flights through that many distinct
        airports, returning to its home base (airport continuity).
      - Fleet type alternates A320/B737 by aircraft index, as in the
        baseline network.
      - A fixed per-leg duration pattern and a fixed turnaround buffer
        (> min_turnaround_min) are reused for every aircraft and every
        network size, so operational assumptions stay consistent as the
        network grows.
      - Flight and aircraft IDs are unique by construction (sequential,
        zero-padded).
      - All flights fall on the single SCALED_OPERATING_DATE, matching
        `milp_inputs.EXPECTED_OPERATING_DATE`.

    `num_flights` must equal `num_aircraft * SCALED_LEGS_PER_AIRCRAFT` (the
    same fixed rotation length as the baseline network). Returns
    (aircraft_df, flights_df) -- purely in-memory; nothing is written to
    disk and the module-level AIRCRAFT/FLIGHTS baseline data is untouched.
    """
    if num_flights <= 0 or num_aircraft <= 0:
        raise ValueError("num_flights and num_aircraft must be positive.")
    if num_flights != num_aircraft * SCALED_LEGS_PER_AIRCRAFT:
        raise ValueError(
            f"num_flights ({num_flights}) must equal num_aircraft "
            f"({num_aircraft}) * {SCALED_LEGS_PER_AIRCRAFT} legs/aircraft, "
            "matching the baseline network's fixed-size rotations."
        )
    if len(SCALED_AIRPORT_POOL) < SCALED_LEGS_PER_AIRCRAFT:
        raise ValueError("Airport pool too small for the configured rotation length.")

    rng = random.Random(seed)

    aircraft_rows = []
    flight_rows = []
    initial_delays: dict[str, int] = {}

    for ac_idx in range(1, num_aircraft + 1):
        aircraft_id = f"AC{ac_idx:03d}"
        aircraft_type = "A320" if ac_idx % 2 == 1 else "B737"
        cycle = rng.sample(SCALED_AIRPORT_POOL, SCALED_LEGS_PER_AIRCRAFT)
        home_base = cycle[0]

        aircraft_rows.append({
            "aircraft_id": aircraft_id,
            "aircraft_type": aircraft_type,
            "home_base": home_base,
            "min_turnaround_min": SCALED_MIN_TURNAROUND_MIN,
        })

        stagger_min = (ac_idx - 1) % SCALED_STAGGER_MODULUS
        current_departure_min = SCALED_START_BASE_MIN + stagger_min

        for leg in range(SCALED_LEGS_PER_AIRCRAFT):
            origin = cycle[leg]
            destination = cycle[(leg + 1) % SCALED_LEGS_PER_AIRCRAFT]
            duration_min = SCALED_LEG_DURATIONS_MIN[leg]
            departure_min = current_departure_min
            arrival_min = departure_min + duration_min

            flight_number = (ac_idx - 1) * SCALED_LEGS_PER_AIRCRAFT + leg + 1
            flight_id = f"F{flight_number:04d}"

            flight_rows.append({
                "flight_id": flight_id,
                "aircraft_id": aircraft_id,
                "origin": origin,
                "destination": destination,
                "scheduled_departure_utc": _scaled_minutes_to_timestamp(departure_min),
                "scheduled_arrival_utc": _scaled_minutes_to_timestamp(arrival_min),
            })

            if leg == 0:
                # Seeded, deterministic initial disruption on the first leg of
                # roughly half of all rotations -- the same style as the
                # baseline network's `initial_delays` mapping, generalized
                # to any fleet size instead of 4 hardcoded flight IDs.
                initial_delays[flight_id] = rng.randint(15, 60) if rng.random() < 0.5 else 0

            current_departure_min = arrival_min + SCALED_TURNAROUND_BUFFER_MIN

    aircraft_df = pd.DataFrame(aircraft_rows)
    flights_df = pd.DataFrame(
        flight_rows,
        columns=[
            "flight_id", "aircraft_id", "origin", "destination",
            "scheduled_departure_utc", "scheduled_arrival_utc",
        ],
    )
    for column in ["scheduled_departure_utc", "scheduled_arrival_utc"]:
        flights_df[column] = pd.to_datetime(flights_df[column], utc=True)

    flights_df["initial_delay_minutes"] = (
        flights_df["flight_id"].map(initial_delays).fillna(0).astype(int)
    )
    flights_df["disruption_source"] = flights_df["initial_delay_minutes"].apply(
        lambda x: "synthetic_initial_disruption" if x > 0 else "none"
    )

    validate_network(aircraft_df, flights_df)  # REUSE the existing validator, unmodified

    return aircraft_df, flights_df


def build_scaled_milp_params(
    aircraft_df: pd.DataFrame,
    flights_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build the MILP-specific supplementary parameter tables for a
    generated scaled network (milp_aircraft_params / milp_flight_params /
    milp_model_params), using the IDENTICAL illustrative USD placeholders
    and provenance note as
    data/synthetic/operations/{milp_aircraft_params.csv,milp_flight_params.csv,
    milp_model_params.json}. Only network size varies across Task 8
    configurations -- cost assumptions, thresholds, prep time, and initial
    availability are reused unchanged."""
    aircraft_params_df = pd.DataFrame({
        "aircraft_id": aircraft_df["aircraft_id"],
        "initial_availability_utc": pd.Timestamp(f"{SCALED_OPERATING_DATE} 00:00:00", tz="UTC"),
        "prep_time_min": SCALED_PREP_TIME_MIN,
    })

    type_by_aircraft = aircraft_df.set_index("aircraft_id")["aircraft_type"]
    required_type = flights_df["aircraft_id"].map(type_by_aircraft)

    flight_params_df = pd.DataFrame({
        "flight_id": flights_df["flight_id"],
        "required_aircraft_type": required_type.to_numpy(),
        "max_permitted_delay_min": SCALED_MAX_PERMITTED_DELAY_MIN,
        "cancellation_cost_usd": SCALED_CANCELLATION_COST_USD,
        "delay_cost_per_min_usd": SCALED_DELAY_COST_PER_MIN_USD,
    })

    model_params = {
        "currency": "USD",
        "excess_delay_penalty_per_min_usd": SCALED_EXCESS_DELAY_PENALTY_PER_MIN_USD,
        "source": (
            "SYNTHETIC -- illustrative Task 8 scalability-analysis parameters, "
            "identical in value to data/synthetic/operations/milp_model_params.json "
            "(Milestone 1 defaults). NOT real airline operating costs. Only network "
            "size (flight/aircraft count) varies across Task 8 configurations; cost "
            "coefficients are held fixed so growth effects are not confounded with "
            "cost changes."
        ),
        "approved_on": "milestone_1",
        "reference_operating_date_utc": SCALED_OPERATING_DATE,
    }

    return aircraft_params_df, flight_params_df, model_params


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
