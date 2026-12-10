"""Capability registry and request validation for the operations assistant
backend (Level 7 / interactive-assistant foundation).

WHAT THIS MODULE IS
--------------------
A centralized, closed list of the operations the assistant backend supports
against the frozen MILP v1.0 formulation (src/optimization/milp_model.py,
src/optimization/milp_inputs.py). Nothing here performs optimization itself;
this module only describes *what* is supported, validates *parameters*
against the real flights/aircraft network, and classifies *how* a validated
operation must be executed:

  - "additive_constraint": applied to a FRESH build of the existing MILP
    model at the SAME objective coefficients, by adding one additional
    linear constraint over the existing x[i,k] / y[i] decision variables.
    Executed by experiment_runner.run_counterfactual().
  - "rebuild_required": changes an objective coefficient. Per the frozen
    Big-M derivation in milp_inputs.py (D_iw_max depends on the objective
    upper bound U = sum_i C_i^can, which depends on the cancellation cost),
    this REQUIRES reassembling MilpInputs from scratch and rebuilding the
    complete model -- it can never be expressed as an additive constraint
    on an already-built model. Executed by sensitivity.run_penalty_rebuild() /
    sensitivity.run_penalty_requests().
  - "orchestration": a workflow that composes other capabilities / modules
    (sensitivity sweeps, plan comparison) rather than touching the MILP
    directly.

This module deliberately does NOT allow arbitrary Python execution, free-form
mathematical expressions, or new constraint types beyond the ten explicitly
registered below. Anything outside that list is reported through
`resolve_capability` as UNSUPPORTED with the specific missing data/model
extension named -- never silently ignored and never fabricated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import math

import numpy as np

from src.optimization.milp_inputs import MilpInputs

# ---------------------------------------------------------------------------
# Frozen MILP v1.0 constraint reference (C1-C11). These descriptions are
# transcribed from the constraint-building functions and their docstrings in
# src/optimization/milp_model.py / docs/level_4_milp_formulation.md -- they
# are facts about the existing frozen formulation, not new claims.
# ---------------------------------------------------------------------------
MILP_CONSTRAINT_REFERENCE: dict[str, str] = {
    "C1": "Every flight is either assigned to exactly one compatible aircraft or cancelled: "
          "sum_k x[i,k] + y[i] = 1.",
    "C2": "An assigned aircraft must be compatible with the flight's required aircraft type "
          "(A_ik compatibility matrix).",
    "C3": "Incoming sequencing: a flight operated on aircraft k is either that aircraft's first "
          "flight (u[i,k]) or immediately preceded by another flight on k (z[j,i,k]).",
    "C4": "Outgoing sequencing: a flight operated on aircraft k is either that aircraft's last "
          "flight (v[i,k]) or immediately followed by another flight on k (z[i,j,k]).",
    "C5": "Each aircraft has at most one first flight and at most one last flight.",
    "C6": "An aircraft's first flight must match its known initial location (g_ik).",
    "C7": "Initial availability Big-M: a flight cannot depart (even with delay) before its "
          "aircraft's initial availability + prep time, if it is that aircraft's first flight.",
    "C8": "Scenario-specific turnaround delay propagation: a flight following another on the "
          "same aircraft cannot depart before the predecessor's arrival + minimum turnaround.",
    "C9": "Soft preferred-delay threshold: d[i,omega] <= L_i*(1 - y[i]) + e[i,omega], with "
          "non-negative excess delay e[i,omega] priced in the objective.",
    "C10": "Scenario-specific initial disruption floor: d[i,omega] >= b[i,omega]*(1 - y[i]).",
    "C11": "Variable domain verification: x, y, z, u, v are binary; d, e are continuous and "
           "non-negative.",
}

EXECUTION_KIND_ADDITIVE = "additive_constraint"
EXECUTION_KIND_REBUILD = "rebuild_required"
EXECUTION_KIND_ORCHESTRATION = "orchestration"


@dataclass(frozen=True)
class CapabilitySpec:
    """Describes one supported assistant-backend operation."""

    name: str
    description: str
    required_params: tuple[str, ...]
    execution_kind: str
    known_limitations: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating one requested operation against the real network
    and the capability's own parameter contract. Never raises -- callers
    check `ok` and act on `errors` instead, so that an invalid request can be
    rejected with a clear reason before any optimization is attempted."""

    ok: bool
    capability: str
    normalized_params: dict[str, Any]
    errors: tuple[str, ...] = field(default_factory=tuple)


CAPABILITIES: dict[str, CapabilitySpec] = {
    "force_operate": CapabilitySpec(
        name="force_operate",
        description="Force a flight to operate (not be cancelled).",
        required_params=("flight_id",),
        execution_kind=EXECUTION_KIND_ADDITIVE,
        known_limitations=(
            "Can still be infeasible if no compatible aircraft/sequencing exists for the flight.",
        ),
    ),
    "force_cancel": CapabilitySpec(
        name="force_cancel",
        description="Force a flight to be cancelled.",
        required_params=("flight_id",),
        execution_kind=EXECUTION_KIND_ADDITIVE,
    ),
    "retain_original_aircraft": CapabilitySpec(
        name="retain_original_aircraft",
        description="Require a flight to keep its originally scheduled aircraft.",
        required_params=("flight_id",),
        execution_kind=EXECUTION_KIND_ADDITIVE,
        known_limitations=(
            "Rejected before solving if the flight's original aircraft is not in the "
            "compatibility matrix (should not occur for the approved synthetic network, "
            "but is checked rather than assumed).",
        ),
    ),
    "require_aircraft": CapabilitySpec(
        name="require_aircraft",
        description="Require a flight to use a specified, compatible aircraft.",
        required_params=("flight_id", "aircraft_id"),
        execution_kind=EXECUTION_KIND_ADDITIVE,
        known_limitations=("Rejected before solving if the aircraft is not compatible with the flight.",),
    ),
    "prohibit_assignment": CapabilitySpec(
        name="prohibit_assignment",
        description="Prohibit a specified flight/aircraft assignment.",
        required_params=("flight_id", "aircraft_id"),
        execution_kind=EXECUTION_KIND_ADDITIVE,
        known_limitations=(
            "If the pair is already incompatible, the restriction is a documented no-op "
            "(it was already impossible) rather than an error.",
        ),
    ),
    "max_cancellations": CapabilitySpec(
        name="max_cancellations",
        description="Set a hard maximum number of cancellations across the whole network.",
        required_params=("max_count",),
        execution_kind=EXECUTION_KIND_ADDITIVE,
    ),
    "set_cancellation_penalty": CapabilitySpec(
        name="set_cancellation_penalty",
        description="Change the (uniform) cancellation cost coefficient.",
        required_params=("cancellation_cost_usd",),
        execution_kind=EXECUTION_KIND_REBUILD,
        known_limitations=(
            "Changes an objective coefficient that the frozen Big-M derivation depends on, "
            "so this always triggers a full MilpInputs reassembly + model rebuild; it can "
            "never be applied as an additive constraint to an already-built model.",
        ),
    ),
    "set_delay_penalty": CapabilitySpec(
        name="set_delay_penalty",
        description="Change the (uniform) delay cost-per-minute coefficient.",
        required_params=("delay_cost_per_min_usd",),
        execution_kind=EXECUTION_KIND_REBUILD,
        known_limitations=(
            "Changes an objective coefficient that the frozen Big-M derivation depends on, "
            "so this always triggers a full MilpInputs reassembly + model rebuild.",
        ),
    ),
    "run_sensitivity_experiments": CapabilitySpec(
        name="run_sensitivity_experiments",
        description="Run independent cancellation-penalty sensitivity experiments (+10%..+50%).",
        required_params=(),
        execution_kind=EXECUTION_KIND_ORCHESTRATION,
    ),
    "compare_recovery_plans": CapabilitySpec(
        name="compare_recovery_plans",
        description="Compare two recovery plans (assignments, cancellations, delays, cost).",
        required_params=("plan_a", "plan_b"),
        execution_kind=EXECUTION_KIND_ORCHESTRATION,
    ),
}

# Capabilities explicitly out of scope for this foundation, with the reason
# and the missing data/model extension named precisely (requirement J).
# Never pretend these exist; never silently ignore a request for them.
UNSUPPORTED_CAPABILITIES: dict[str, str] = {
    "passenger_connection_protection": (
        "Not supported: no passenger itinerary or connection model exists in the current "
        "data or MILP formulation (flights.csv / milp_flight_params.csv have no passenger "
        "or connection data). Would require a new passenger-itinerary dataset and new "
        "connection-preservation constraints in the MILP."
    ),
    "crew_scheduling": (
        "Not supported: no crew roster, duty-time, or legality data exists in the current "
        "dataset. Would require crew data and new crew-pairing constraints."
    ),
    "maintenance_scheduling": (
        "Not supported: no maintenance-event or aircraft-downtime data exists in the current "
        "dataset. Would require a maintenance calendar and new availability constraints."
    ),
    "ferry_flights": (
        "Not supported: the MILP only sequences existing scheduled flights (arcs built from "
        "the existing flight list); it has no concept of an empty repositioning leg. Would "
        "require new ferry-flight candidate arcs and associated cost terms."
    ),
    "airport_curfews": (
        "Not supported: no airport curfew/operating-hours data exists in the current dataset. "
        "Would require curfew windows per airport and new time-window constraints."
    ),
    "arbitrary_new_constraint": (
        "Not supported: this backend only accepts the ten registered capabilities; it does "
        "not accept free-form mathematical constraints or arbitrary code. A new constraint "
        "type would require it to be explicitly designed, reviewed, and registered here."
    ),
}


def list_capabilities() -> list[dict[str, Any]]:
    """Serializable summary of every supported capability, for the recovery
    context builder and for any caller that wants to know what the backend
    can do before asking it to do anything."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "required_params": list(spec.required_params),
            "execution_kind": spec.execution_kind,
            "known_limitations": list(spec.known_limitations),
        }
        for spec in CAPABILITIES.values()
    ]


def resolve_capability(name: str) -> dict[str, Any]:
    """Look up one capability by name. Returns either the capability's own
    spec (as a dict) or, for a name in UNSUPPORTED_CAPABILITIES or any other
    unknown name, a structured "unsupported" response naming the reason.
    Never raises on an unknown name -- an unsupported request is an expected,
    structured outcome, not an error."""
    if name in CAPABILITIES:
        spec = CAPABILITIES[name]
        return {
            "supported": True,
            "name": spec.name,
            "description": spec.description,
            "required_params": list(spec.required_params),
            "execution_kind": spec.execution_kind,
            "known_limitations": list(spec.known_limitations),
        }
    reason = UNSUPPORTED_CAPABILITIES.get(
        name,
        f"Not supported: {name!r} is not one of the registered capabilities "
        f"({sorted(CAPABILITIES)}) and is not a recognized named limitation either. "
        "Treat this as an unknown/unimplemented operation, not a bug.",
    )
    return {"supported": False, "name": name, "reason": reason}


def _known_flight_ids(inputs: MilpInputs) -> set[str]:
    return set(inputs.flights["flight_id"].astype(str))


def _known_aircraft_ids(inputs: MilpInputs) -> set[str]:
    return set(inputs.aircraft["aircraft_id"].astype(str))


def _is_compatible(inputs: MilpInputs, flight_id: str, aircraft_id: str) -> bool:
    A_ik = inputs.compatibility_matrix
    if flight_id not in A_ik.index or aircraft_id not in A_ik.columns:
        return False
    return bool(A_ik.loc[flight_id, aircraft_id] == 1)


def validate_max_count(value: Any, n_flights: int) -> tuple[int | None, str | None]:
    """Strict max_count validation: integral types only (Python int or NumPy
    integer). bool/np.bool_, floats (even 3.0), strings and None are rejected;
    so are negatives and values above the flight count. Returns
    (normalized_int, None) or (None, error_message)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None, f"max_count must be an integer (got {type(value).__name__})."
    n = int(value)
    if n < 0:
        return None, "max_count must be >= 0."
    if n > n_flights:
        return None, (
            f"max_count ({n}) exceeds the total number of flights ({n_flights}); "
            "this restriction would never bind and is rejected as a likely input error."
        )
    return n, None


def validate_penalty_value(key: str, value: Any) -> tuple[float | None, str | None]:
    """Strict penalty validation: a real numeric type (Python int/float or
    NumPy integer/floating), finite and >= 0. bool/np.bool_, strings, None,
    NaN and +/-infinity are rejected. Returns (normalized_float, None) or
    (None, error_message)."""
    msg = f"{key} must be a finite non-negative number."
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None, msg
    try:
        f = float(value)
    except (OverflowError, ValueError):
        return None, msg
    if not math.isfinite(f) or f < 0:
        return None, msg
    return f, None


def validate_request(capability: str, params: dict[str, Any], inputs: MilpInputs) -> ValidationResult:
    """Validate ONE requested operation's parameters against the real
    flights/aircraft network before any optimization is attempted. Checks,
    in order: capability exists and is not an orchestration-only capability,
    required parameters are present, referenced flight/aircraft IDs exist,
    and (for assignment-type capabilities) the assignment is compatible.
    Never guesses an ID and never silently relaxes a bad parameter."""
    resolved = resolve_capability(capability)
    if not resolved["supported"]:
        return ValidationResult(False, capability, {}, (resolved["reason"],))

    spec = CAPABILITIES[capability]
    if spec.execution_kind == EXECUTION_KIND_ORCHESTRATION:
        return ValidationResult(
            False, capability, {},
            (f"{capability!r} is an orchestration capability (runs a workflow of other "
             "modules), not a single counterfactual restriction. Call it directly rather "
             "than through validate_request/run_counterfactual.",),
        )

    errors: list[str] = []
    missing = [p for p in spec.required_params if p not in params]
    if missing:
        errors.append(f"Missing required parameter(s) for {capability!r}: {missing}.")
        return ValidationResult(False, capability, {}, tuple(errors))

    normalized: dict[str, Any] = dict(params)
    flight_ids = _known_flight_ids(inputs)
    aircraft_ids = _known_aircraft_ids(inputs)

    if "flight_id" in spec.required_params:
        fid = str(params["flight_id"])
        normalized["flight_id"] = fid
        if fid not in flight_ids:
            errors.append(f"Unknown flight_id {fid!r}; not present in the operational network.")

    if "aircraft_id" in spec.required_params:
        aid = str(params["aircraft_id"])
        normalized["aircraft_id"] = aid
        if aid not in aircraft_ids:
            errors.append(f"Unknown aircraft_id {aid!r}; not present in the operational network.")

    if capability == "max_cancellations":
        n, err = validate_max_count(params["max_count"], len(flight_ids))
        if err is not None:
            errors.append(err)
        else:
            normalized["max_count"] = n

    if capability in ("require_aircraft", "prohibit_assignment") and not errors:
        if not _is_compatible(inputs, normalized["flight_id"], normalized["aircraft_id"]):
            if capability == "require_aircraft":
                errors.append(
                    f"Flight {normalized['flight_id']!r} is not compatible with aircraft "
                    f"{normalized['aircraft_id']!r} (aircraft-type mismatch); rejected before solving."
                )
            # For prohibit_assignment an incompatible pair is a harmless no-op, not an error --
            # it was already impossible under C2. Flag it for transparency but accept the request.
            else:
                normalized["already_impossible_no_op"] = True

    if capability == "retain_original_aircraft" and not errors:
        orig = inputs.flights.set_index("flight_id").loc[normalized["flight_id"], "aircraft_id"]
        normalized["original_aircraft"] = str(orig)
        if not _is_compatible(inputs, normalized["flight_id"], str(orig)):
            errors.append(
                f"Flight {normalized['flight_id']!r}'s own original aircraft {orig!r} is not in "
                "the compatibility matrix; cannot be required before solving."
            )

    if capability in ("set_cancellation_penalty", "set_delay_penalty") and not errors:
        key = spec.required_params[0]
        value, err = validate_penalty_value(key, params[key])
        if err is not None:
            errors.append(err)
        else:
            normalized[key] = value

    return ValidationResult(not errors, capability, normalized, tuple(errors))


def detect_conflicting_requests(requests: list[dict[str, Any]]) -> list[str]:
    """Reject ambiguous/self-contradictory combinations of ADDITIVE requests
    before they ever reach the solver (e.g. force_operate and force_cancel on
    the same flight, or two different required_aircraft for the same
    flight). This is a pre-solve sanity check, distinct from genuine MILP
    infeasibility, which is still reported honestly if it occurs anyway."""
    errors: list[str] = []
    operate_flights = {r["params"]["flight_id"] for r in requests if r["capability"] == "force_operate"}
    cancel_flights = {r["params"]["flight_id"] for r in requests if r["capability"] == "force_cancel"}
    both = operate_flights & cancel_flights
    if both:
        errors.append(f"Conflicting request: force_operate and force_cancel both given for {sorted(both)}.")

    required_aircraft: dict[str, set[str]] = {}
    for r in requests:
        if r["capability"] == "require_aircraft":
            required_aircraft.setdefault(r["params"]["flight_id"], set()).add(r["params"]["aircraft_id"])
    for fid, acs in required_aircraft.items():
        if len(acs) > 1:
            errors.append(f"Conflicting request: flight {fid} is required onto more than one aircraft: {sorted(acs)}.")

    for fid, acs in required_aircraft.items():
        prohibited = {
            r["params"]["aircraft_id"] for r in requests
            if r["capability"] == "prohibit_assignment" and r["params"]["flight_id"] == fid
        }
        clash = acs & prohibited
        if clash:
            errors.append(
                f"Conflicting request: flight {fid} is both required onto and prohibited from {sorted(clash)}."
            )

    return errors
