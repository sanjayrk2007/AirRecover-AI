"""Tests for src.assistant.entity_resolution (requirement I; testing
checklist #5 exact and ambiguous entity resolution, #6 unknown flight and
aircraft IDs)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.assistant.entity_resolution import resolve_entity
from src.optimization.milp_inputs import assemble_milp_inputs, load_flights


@pytest.fixture(scope="module")
def inputs():
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"], "delay_probability": 0.3, "cancellation_probability": 0.02,
    })
    return assemble_milp_inputs(ml_predictions)


def test_exact_flight_id_resolves(inputs):
    result = resolve_entity("flight", "F003", inputs)
    assert result.outcome == "resolved"
    assert result.resolved_id == "F003"


def test_exact_aircraft_id_resolves(inputs):
    result = resolve_entity("aircraft", "AC002", inputs)
    assert result.outcome == "resolved"
    assert result.resolved_id == "AC002"


def test_unique_route_resolves(inputs):
    # F003 is the only flight CLT -> MIA in the synthetic network.
    result = resolve_entity("flight", "CLT-MIA", inputs)
    assert result.outcome == "resolved"
    assert result.resolved_id == "F003"


def test_ambiguous_route_requests_clarification(inputs):
    # DFW -> ORD is flown by more than one flight (F001 and F011).
    result = resolve_entity("flight", "DFW to ORD", inputs)
    assert result.outcome == "ambiguous"
    assert result.resolved_id is None
    assert len(result.candidates) > 1


def test_unknown_flight_id_reported(inputs):
    result = resolve_entity("flight", "F999", inputs)
    assert result.outcome == "unknown"
    assert result.resolved_id is None


def test_unknown_aircraft_id_reported(inputs):
    result = resolve_entity("aircraft", "AC999", inputs)
    assert result.outcome == "unknown"


def test_unsupported_entity_type_rejected(inputs):
    result = resolve_entity("crew_member", "John Smith", inputs)
    assert result.outcome == "unsupported_entity_type"


def test_never_guesses_a_flight_id_from_garbage_input(inputs):
    result = resolve_entity("flight", "somewhere vague", inputs)
    assert result.outcome == "unknown"
    assert result.resolved_id is None
