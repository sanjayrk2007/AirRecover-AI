import pandas as pd
import pytest
from src.optimization.milp_arcs import build_sequencing_arcs
@pytest.fixture
def aircraft():
    return pd.DataFrame([
        {
            "aircraft_id": "AC001",
            "aircraft_type": "A320",
        },
        {
            "aircraft_id": "AC002",
            "aircraft_type": "A320",
        },
    ])


def make_flights():
    return pd.DataFrame([
        {
            "flight_id": "F001",
            "aircraft_id": "AC001",
            "origin": "MAA",
            "destination": "DEL",
            "scheduled_departure_utc": "2026-06-15 08:00:00",
        },
        {
            "flight_id": "F002",
            "aircraft_id": "AC001",
            "origin": "DEL",
            "destination": "BOM",
            "scheduled_departure_utc": "2026-06-15 10:20:00",
        },
        {
            "flight_id": "F003",
            "aircraft_id": "AC001",
            "origin": "BLR",
            "destination": "HYD",
            "scheduled_departure_utc": "2026-06-15 11:00:00",
        },
    ])


def test_airport_connectivity(aircraft):
    arcs = build_sequencing_arcs(make_flights(), aircraft)

    assert ("F001", "F002", "AC001") in arcs
    assert ("F001", "F003", "AC001") not in arcs


def test_same_type_aircraft_compatibility(aircraft):
    arcs = build_sequencing_arcs(make_flights(), aircraft)

    assert ("F001", "F002", "AC001") in arcs
    assert ("F001", "F002", "AC002") in arcs


def test_insufficient_scheduled_turnaround_does_not_remove_arc(
    aircraft,
):
    arcs = build_sequencing_arcs(make_flights(), aircraft)

    # F001 arrives at 10:00 in the actual dataset.
    # F002 departs at 10:20, while turnaround is 45 minutes.
    # Arc construction must not enforce turnaround feasibility.

    assert ("F001", "F002", "AC001") in arcs


def test_unknown_aircraft_raises_error(aircraft):
    flights = make_flights()
    flights.loc[0, "aircraft_id"] = "UNKNOWN"

    with pytest.raises(ValueError):
        build_sequencing_arcs(flights, aircraft)


def test_duplicate_flight_ids_raise_error(aircraft):
    flights = make_flights()
    flights.loc[1, "flight_id"] = "F001"

    with pytest.raises(ValueError):
        build_sequencing_arcs(flights, aircraft)


def test_invalid_timestamp_raises_error(aircraft):
    flights = make_flights()
    flights.loc[0, "scheduled_departure_utc"] = "invalid"

    with pytest.raises(ValueError):
        build_sequencing_arcs(flights, aircraft)
