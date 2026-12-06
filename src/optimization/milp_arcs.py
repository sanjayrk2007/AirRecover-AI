from itertools import combinations
import pandas as pd
def build_sequencing_arcs(
    flights: pd.DataFrame,
    aircraft: pd.DataFrame,
) -> list[tuple[str, str, str]]:
    """
    Construct candidate flight-to-flight sequencing arcs.

    An arc (i, j, k) means flight j may immediately
    follow flight i on aircraft k.

    Aircraft compatibility is based on aircraft type.
    Airport connectivity and chronological ordering are
    checked here.

    Actual turnaround feasibility is enforced later
    through MILP constraints.
    """

    required_flight_columns = {
        "flight_id",
        "aircraft_id",
        "origin",
        "destination",
        "scheduled_departure_utc",
    }

    required_aircraft_columns = {
        "aircraft_id",
        "aircraft_type",
    }

    if not required_flight_columns.issubset(flights.columns):
        raise ValueError("Missing required flight columns.")

    if not required_aircraft_columns.issubset(aircraft.columns):
        raise ValueError("Missing required aircraft columns.")

    if flights["flight_id"].duplicated().any():
        raise ValueError("Duplicate flight IDs detected.")

    if aircraft["aircraft_id"].duplicated().any():
        raise ValueError("Duplicate aircraft IDs detected.")

    aircraft_type_by_id = aircraft.set_index(
        "aircraft_id"
    )["aircraft_type"]

    flight_types = flights["aircraft_id"].map(
        aircraft_type_by_id
    )

    if flight_types.isna().any():
        raise ValueError(
            "Some flights reference unknown aircraft IDs."
        )

    working_flights = flights.copy()

    working_flights["_aircraft_type"] = flight_types

    working_flights["_departure"] = pd.to_datetime(
        working_flights["scheduled_departure_utc"],
        format="mixed",
        utc=True,
        errors="raise",
    )

    if working_flights["_departure"].isna().any():
        raise ValueError("Invalid flight departure timestamps.")

    arcs = []

    for aircraft_row in aircraft.itertuples(index=False):
        aircraft_id = aircraft_row.aircraft_id
        aircraft_type = aircraft_row.aircraft_type

        compatible_flights = (
            working_flights[
                working_flights["_aircraft_type"] == aircraft_type
            ]
            .sort_values("_departure")
            .to_dict("records")
        )

        for flight_i, flight_j in combinations(
            compatible_flights, 2
        ):
            if flight_i["_departure"] >= flight_j["_departure"]:
                continue

            if flight_i["destination"] != flight_j["origin"]:
                continue

            arcs.append((
                flight_i["flight_id"],
                flight_j["flight_id"],
                aircraft_id,
            ))

    return arcs
