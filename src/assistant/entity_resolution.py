"""Conservative, deterministic entity resolution (requirement I).

No LLM is used to make an authoritative entity-resolution decision here --
resolution is pure, deterministic lookup against the real flights/aircraft
network (MilpInputs.flights / MilpInputs.aircraft). Behavior:

  exact flight_id / aircraft_id          -> accept
  one unique route match (origin+dest)   -> accept
  multiple matches                       -> request clarification
  no match                               -> report unknown entity
  unsupported entity type                -> reject

Never guesses an ID.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.optimization.milp_inputs import MilpInputs

SUPPORTED_ENTITY_TYPES = ("flight", "aircraft")


@dataclass(frozen=True)
class EntityResolutionResult:
    outcome: str  # "resolved" | "ambiguous" | "unknown" | "unsupported_entity_type"
    entity_type: str | None
    resolved_id: str | None
    candidates: tuple[str, ...] = field(default_factory=tuple)
    message: str = ""


def resolve_flight_id(query: str, inputs: MilpInputs) -> EntityResolutionResult:
    """Resolve a flight reference: exact flight_id first, else a unique
    route (origin -> destination) match parsed from `query`."""
    flights = inputs.flights
    known_ids = set(flights["flight_id"].astype(str))
    q = query.strip()

    if q in known_ids:
        return EntityResolutionResult("resolved", "flight", q, (q,), f"Exact flight_id match: {q}.")

    route_matches = _route_candidates(q, flights)
    if len(route_matches) == 1:
        fid = route_matches[0]
        return EntityResolutionResult(
            "resolved", "flight", fid, (fid,), f"Unique route match for {q!r}: {fid}."
        )
    if len(route_matches) > 1:
        return EntityResolutionResult(
            "ambiguous", "flight", None, tuple(route_matches),
            f"{q!r} matches more than one flight on that route: {sorted(route_matches)}. "
            "Please specify the exact flight_id.",
        )

    return EntityResolutionResult(
        "unknown", "flight", None, (),
        f"{q!r} does not match any known flight_id or an unambiguous route in the operational network.",
    )


def resolve_aircraft_id(query: str, inputs: MilpInputs) -> EntityResolutionResult:
    """Resolve an aircraft reference: exact aircraft_id only (no fuzzy or
    type-based matching -- an aircraft TYPE is not a unique aircraft)."""
    aircraft = inputs.aircraft
    known_ids = set(aircraft["aircraft_id"].astype(str))
    q = query.strip()

    if q in known_ids:
        return EntityResolutionResult("resolved", "aircraft", q, (q,), f"Exact aircraft_id match: {q}.")

    return EntityResolutionResult(
        "unknown", "aircraft", None, (),
        f"{q!r} does not match any known aircraft_id in the operational network.",
    )


def _route_candidates(query: str, flights) -> list[str]:
    """Parse a simple 'ORIGIN-DESTINATION', 'ORIGIN to DESTINATION', or
    'ORIGIN->DESTINATION' route reference and return matching flight_ids.
    Returns an empty list if `query` does not look like a route reference at
    all (rather than guessing) -- this is intentionally narrow."""
    normalized = query.strip().upper()
    for sep in (" TO ", "->", "-", ">"):
        if sep in normalized:
            parts = [p.strip() for p in normalized.split(sep, 1)]
            if len(parts) == 2 and all(parts):
                origin, destination = parts
                matches = flights[(flights["origin"] == origin) & (flights["destination"] == destination)]
                return sorted(matches["flight_id"].astype(str).tolist())
    return []


def resolve_entity(entity_type: str, query: str, inputs: MilpInputs) -> EntityResolutionResult:
    """Single entry point: dispatch by entity_type, reject anything outside
    SUPPORTED_ENTITY_TYPES rather than guessing what was meant."""
    if entity_type not in SUPPORTED_ENTITY_TYPES:
        return EntityResolutionResult(
            "unsupported_entity_type", None, None, (),
            f"Entity type {entity_type!r} is not supported for resolution "
            f"(supported: {SUPPORTED_ENTITY_TYPES}).",
        )
    if entity_type == "flight":
        return resolve_flight_id(query, inputs)
    return resolve_aircraft_id(query, inputs)
