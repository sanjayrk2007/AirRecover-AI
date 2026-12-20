"""MILP v1.0 input preparation layer (Milestone 1).

This module assembles the data inputs required by the frozen MILP v1.0
formulation (see docs/level_4_milp_formulation.md) -- aircraft-flight
compatibility (A_ik), initial aircraft location (P_k / g_ik) and
availability (O_k), preferred SOFT delay thresholds (L_i), and illustrative
USD cost parameters -- from the existing synthetic operational network plus
new, explicitly-labeled supplementary parameter files.

STRICT SCOPE (Milestone 1): this module ONLY prepares and validates MILP
input parameters. It does NOT implement the MILP solver, and it does NOT
modify or replace the existing heuristic recovery optimizer in
optimize_recovery.py. The scenario-probability layer (b_i_omega) is REUSED,
not duplicated, via scenario_framework.build_network_scenarios.

DATA PROVENANCE: data/synthetic/operations/{flights,aircraft}.csv are
UNCHANGED -- original operational data is preserved exactly. New
supplementary files add MILP-specific parameters only:
  - milp_aircraft_params.csv : initial_availability_utc (O_k), prep_time_min (R_ik^start)
  - milp_flight_params.csv   : required_aircraft_type, max_permitted_delay_min (L_i, SOFT),
                                cancellation_cost_usd (C_i^can), delay_cost_per_min_usd (C_i^delay)
  - milp_model_params.json   : excess_delay_penalty_per_min_usd (C^penalty), currency, provenance

SOFT THRESHOLD FORMULATION (prepared here, NOT solved here):
    d_i_omega <= L_i * (1 - y_i) + e_i_omega,   e_i_omega >= 0
Excess delay e_i_omega is intended to incur the excess_delay_penalty_per_min_usd
rate in the eventual MILP objective. No hard operational delay limit is
encoded for Milestone 1 -- the current synthetic dataset contains no
verified regulatory or operational limit to encode as one (approved
decision #5).

BIG-M CORRECTION: because e_i_omega is unbounded above, d_i_omega no
longer has an implicit upper bound of L_i under the soft formulation, so
the turnaround Big-M (M_ijk) can no longer be derived from L_i. PuLP's
constraint API is strictly linear (LpConstraint: a1x1+...+anxn <=/=/>= b)
with no indicator-constraint primitive, and CBC is not reachable through
PuLP in a way that exposes one either -- confirmed from PuLP's own
documentation -- so indicator constraints are not an option for the
intended PuLP/CBC implementation and Big-M remains required.

Instead of an arbitrary or midnight-derived planning horizon cap, this module
derives scenario-specific delay upper bounds D_iw_max from the known feasible
all-flights-cancelled incumbent (y_i = 1 for all i):
    U = sum_i C_i^can
Since all objective terms are non-negative, any optimal solution has
objective <= U, which implies p_w * C_i^delay * d_iw <= U, and therefore:
    D_iw_max = U / (p_w * C_i^delay)
for every flight i and every retained scenario w (p_w > 0). These bounds
preserve at least one optimal solution (they do not preserve every
higher-cost feasible solution with objective > U) and yield scenario-specific
turnaround Big-M constants M_ijkw (M_ik^start is unaffected -- see
compute_initial_availability_big_m).

ALL MONETARY PARAMETERS ARE ILLUSTRATIVE USD PLACEHOLDERS, approved for
Milestone 1, and are NOT real American Airlines or any airline's actual
operating costs. See milp_model_params.json for the full provenance note.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.optimization.scenario_framework import ScenarioSpec, build_network_scenarios

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data/synthetic/operations"

AIRCRAFT_PATH = INPUT_DIR / "aircraft.csv"
FLIGHTS_PATH = INPUT_DIR / "flights.csv"
MILP_AIRCRAFT_PARAMS_PATH = INPUT_DIR / "milp_aircraft_params.csv"
MILP_FLIGHT_PARAMS_PATH = INPUT_DIR / "milp_flight_params.csv"
MILP_MODEL_PARAMS_PATH = INPUT_DIR / "milp_model_params.json"

EXPECTED_OPERATING_DATE = "2026-06-15"
PROBABILITY_SUM_TOLERANCE = 1e-6


class MilpInputError(ValueError):
    """Raised when a MILP v1.0 input parameter fails validation."""


# ---------------------------------------------------------------------------
# Loading (original data untouched; new files purely additive)
# ---------------------------------------------------------------------------

def load_aircraft(path: Path = AIRCRAFT_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def load_flights(path: Path = FLIGHTS_PATH) -> pd.DataFrame:
    flights = pd.read_csv(path)
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)
    return flights


def load_milp_aircraft_params(path: Path = MILP_AIRCRAFT_PARAMS_PATH) -> pd.DataFrame:
    params = pd.read_csv(path)
    params["initial_availability_utc"] = pd.to_datetime(params["initial_availability_utc"], utc=True)
    return params


def load_milp_flight_params(path: Path = MILP_FLIGHT_PARAMS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def load_milp_model_params(path: Path = MILP_MODEL_PARAMS_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_operating_date(flights: pd.DataFrame, expected_date: str = EXPECTED_OPERATING_DATE) -> None:
    dates = sorted(flights["scheduled_departure_utc"].dt.strftime("%Y-%m-%d").unique())
    if dates != [expected_date]:
        raise MilpInputError(
            f"Expected single operating date {expected_date}, found {dates}. "
            "MILP v1.0 Milestone 1 assumes a single-day synthetic network."
        )


def validate_utc_timestamps(df: pd.DataFrame, columns: list[str]) -> None:
    for col in columns:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            raise MilpInputError(f"Column '{col}' is not a datetime dtype.")
        if df[col].dt.tz is None:
            raise MilpInputError(f"Column '{col}' is timezone-naive; all MILP timestamps must be UTC-aware.")
        if str(df[col].dt.tz) != "UTC":
            raise MilpInputError(f"Column '{col}' is not in UTC: {df[col].dt.tz}.")


def validate_no_missing_values(df: pd.DataFrame, required_columns: list[str], label: str) -> None:
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise MilpInputError(f"{label}: missing required columns {missing_cols}.")
    na_counts = df[required_columns].isna().sum()
    bad = na_counts[na_counts > 0]
    if not bad.empty:
        raise MilpInputError(f"{label}: missing values found in columns: {bad.to_dict()}.")


def validate_aircraft_params(aircraft: pd.DataFrame, aircraft_params: pd.DataFrame) -> None:
    validate_no_missing_values(
        aircraft_params, ["aircraft_id", "initial_availability_utc", "prep_time_min"], "milp_aircraft_params.csv"
    )
    validate_utc_timestamps(aircraft_params, ["initial_availability_utc"])

    known = set(aircraft["aircraft_id"])
    given = set(aircraft_params["aircraft_id"])
    if given != known:
        raise MilpInputError(
            f"milp_aircraft_params.csv aircraft_id mismatch. Missing: {sorted(known - given)}; "
            f"unexpected: {sorted(given - known)}."
        )
    if (aircraft_params["prep_time_min"] < 0).any():
        raise MilpInputError("prep_time_min (R_ik^start) must be non-negative.")


def validate_flight_params(flights: pd.DataFrame, flight_params: pd.DataFrame, aircraft: pd.DataFrame) -> None:
    required_cols = [
        "flight_id", "required_aircraft_type", "max_permitted_delay_min",
        "cancellation_cost_usd", "delay_cost_per_min_usd",
    ]
    validate_no_missing_values(flight_params, required_cols, "milp_flight_params.csv")

    known = set(flights["flight_id"])
    given = set(flight_params["flight_id"])
    if given != known:
        raise MilpInputError(
            f"milp_flight_params.csv flight_id mismatch. Missing: {sorted(known - given)}; "
            f"unexpected: {sorted(given - known)}."
        )

    known_types = set(aircraft["aircraft_type"])
    bad_types = set(flight_params["required_aircraft_type"]) - known_types
    if bad_types:
        raise MilpInputError(f"required_aircraft_type contains unknown aircraft types: {sorted(bad_types)}.")

    if (flight_params["max_permitted_delay_min"] <= 0).any():
        raise MilpInputError("max_permitted_delay_min (L_i, soft threshold) must be strictly positive.")
    if (flight_params["cancellation_cost_usd"] <= 0).any():
        raise MilpInputError("cancellation_cost_usd (C_i^can) must be strictly positive.")
    if (flight_params["delay_cost_per_min_usd"] <= 0).any():
        raise MilpInputError("delay_cost_per_min_usd (C_i^delay) must be strictly positive.")


def validate_model_params(model_params: dict) -> None:
    required_keys = ["currency", "excess_delay_penalty_per_min_usd"]
    missing = [k for k in required_keys if k not in model_params]
    if missing:
        raise MilpInputError(f"milp_model_params.json missing required keys: {missing}.")
    if model_params["currency"] != "USD":
        raise MilpInputError(f"Expected currency USD, found {model_params['currency']!r}.")
    if model_params["excess_delay_penalty_per_min_usd"] <= 0:
        raise MilpInputError("excess_delay_penalty_per_min_usd (C^penalty) must be strictly positive.")


def validate_penalty_ordering(flight_params: pd.DataFrame, model_params: dict) -> None:
    """Confirm the one dimensionally-valid ordering check: the excess-delay
    penalty rate must exceed the ordinary delay-cost rate (both $/minute),
    so the soft threshold L_i has real bite once the objective is built.

    cancellation_cost_usd ($/flight) is NOT compared against either
    per-minute rate here: a flight-level cost and a per-minute rate are
    different units, and comparing them directly is dimensionally
    inconsistent. Whether cancellation is cheaper than operating a flight
    at a given delay is a property of the optimizer's objective, evaluated
    against a flight's actual expected delay (and hence total penalty) in
    each scenario -- it is not a parameter-level ordering constraint."""
    penalty = model_params["excess_delay_penalty_per_min_usd"]
    ordinary = flight_params["delay_cost_per_min_usd"]
    if not (penalty > ordinary).all():
        raise MilpInputError(
            "excess_delay_penalty_per_min_usd must exceed delay_cost_per_min_usd for every flight "
            "(both are $/minute rates; the soft threshold L_i must have real bite in the objective)."
        )


def build_compatibility_matrix(
    flights: pd.DataFrame, aircraft: pd.DataFrame, flight_params: pd.DataFrame
) -> pd.DataFrame:
    """Build A_ik as a flight_id x aircraft_id binary DataFrame.
    A_ik = 1 iff aircraft k's type matches flight i's required_aircraft_type
    (approved decision #1: type-based compatibility)."""
    type_by_flight = flight_params.set_index("flight_id")["required_aircraft_type"]
    type_by_aircraft = aircraft.set_index("aircraft_id")["aircraft_type"]

    matrix = pd.DataFrame(index=flights["flight_id"], columns=aircraft["aircraft_id"], dtype=int)
    for fid in flights["flight_id"]:
        required = type_by_flight[fid]
        for ac_id in aircraft["aircraft_id"]:
            matrix.loc[fid, ac_id] = int(type_by_aircraft[ac_id] == required)
    return matrix


def validate_compatibility_matrix(A_ik: pd.DataFrame, flights: pd.DataFrame, aircraft: pd.DataFrame) -> None:
    if set(A_ik.index) != set(flights["flight_id"]):
        raise MilpInputError("Compatibility matrix row index does not match flight_id set.")
    if set(A_ik.columns) != set(aircraft["aircraft_id"]):
        raise MilpInputError("Compatibility matrix column index does not match aircraft_id set.")
    if not A_ik.isin([0, 1]).all().all():
        raise MilpInputError("Compatibility matrix must be binary (0/1).")

    # Every flight must have at least one compatible aircraft, or the MILP
    # is trivially forced to cancel it regardless of cost -- surface this
    # loudly now rather than letting it fall out silently at solve time.
    uncompatible = A_ik.index[A_ik.sum(axis=1) == 0].tolist()
    if uncompatible:
        raise MilpInputError(f"Flights with zero compatible aircraft: {uncompatible}.")

    # Each flight's ORIGINALLY assigned aircraft must remain compatible,
    # since required_aircraft_type is derived from it by construction.
    original_assignment = flights.set_index("flight_id")["aircraft_id"]
    for fid, ac_id in original_assignment.items():
        if A_ik.loc[fid, ac_id] != 1:
            raise MilpInputError(
                f"{fid}: originally-assigned aircraft {ac_id} is not compatible under the "
                "derived required_aircraft_type -- check type-derivation logic."
            )


def validate_initial_location_consistency(aircraft: pd.DataFrame, flights: pd.DataFrame) -> None:
    """P_k = aircraft.home_base. Confirm it is consistent with the first
    flight of each aircraft's ORIGINAL rotation -- a sanity check that the
    baseline network is internally coherent before g_ik is built from it."""
    sorted_flights = flights.sort_values(["aircraft_id", "scheduled_departure_utc"])
    home_base = aircraft.set_index("aircraft_id")["home_base"]
    for ac_id, rot in sorted_flights.groupby("aircraft_id"):
        first_origin = rot.iloc[0]["origin"]
        if home_base[ac_id] != first_origin:
            raise MilpInputError(
                f"{ac_id}: home_base ({home_base[ac_id]}) does not match the original first-flight "
                f"origin ({first_origin}); P_k would be inconsistent with the existing network."
            )


def build_initial_location_indicator(flights: pd.DataFrame, aircraft: pd.DataFrame) -> pd.DataFrame:
    """g_ik = 1 iff flight i's origin equals aircraft k's initial location P_k
    (aircraft.home_base). Used by the frozen formulation's Constraint 6
    (u_ik <= g_ik)."""
    home_base = aircraft.set_index("aircraft_id")["home_base"]
    g = pd.DataFrame(index=flights["flight_id"], columns=aircraft["aircraft_id"], dtype=int)
    for fid, origin in zip(flights["flight_id"], flights["origin"]):
        for ac_id in aircraft["aircraft_id"]:
            g.loc[fid, ac_id] = int(origin == home_base[ac_id])
    return g


# ---------------------------------------------------------------------------
# Objective-derived delay upper bounds D_iw_max (required for valid
# scenario-specific Big-M under the soft-threshold formulation; NOT a
# substitute for L_i and NOT an arbitrary operational delay cap)
# ---------------------------------------------------------------------------

def compute_objective_upper_bound(flight_params: pd.DataFrame) -> float:
    """U = sum_i C_i^can: total cost of the known feasible all-flights-cancelled
    incumbent (y_i = 1 for all i; x = z = u = v = 0; d = e = 0).

    Cancelling all flights is feasible for every constraint C1-C11, and since
    retained scenario probabilities sum to 1, its expected objective equals
    sum_i C_i^can. Derived dynamically from cancellation_cost_usd inputs."""
    if "cancellation_cost_usd" not in flight_params.columns:
        raise MilpInputError("flight_params missing required column 'cancellation_cost_usd'.")
    costs = flight_params["cancellation_cost_usd"]
    if costs.isna().any() or not costs.map(math.isfinite).all() or (costs <= 0).any():
        raise MilpInputError("cancellation_cost_usd (C_i^can) must be finite and strictly positive.")
    return float(costs.sum())


def validate_and_filter_scenarios(
    scenarios: list[ScenarioSpec],
    tolerance: float = PROBABILITY_SUM_TOLERANCE,
) -> list[ScenarioSpec]:
    """Validate scenario probabilities and retain only strictly positive ones.

    Rules:
    - Reject negative or non-finite probabilities.
    - Exclude zero-probability scenarios from optimization (no probability floors).
    - Reject an empty retained scenario set.
    - Require retained probabilities to sum to 1.0 within `tolerance`
      (no silent renormalization).
    """
    if not scenarios:
        raise MilpInputError("Scenario set is empty.")

    retained: list[ScenarioSpec] = []
    for sc in scenarios:
        w = float(sc.weight)
        if not math.isfinite(w):
            raise MilpInputError(f"Scenario '{sc.name}' has non-finite probability {sc.weight!r}.")
        if w < 0.0:
            raise MilpInputError(f"Scenario '{sc.name}' has negative probability {w}.")
        if w > 0.0:
            retained.append(sc)

    if not retained:
        raise MilpInputError(
            "No scenarios with strictly positive probability remain after excluding zero-probability scenarios."
        )

    total = sum(float(sc.weight) for sc in retained)
    if abs(total - 1.0) > tolerance:
        raise MilpInputError(
            f"Retained scenario probabilities must sum to 1.0 within tolerance {tolerance}, got {total:.8f}."
        )
    return retained


def compute_objective_delay_upper_bounds(
    flight_params: pd.DataFrame,
    retained_scenarios: list[ScenarioSpec],
    objective_upper_bound_usd: float | None = None,
) -> pd.DataFrame:
    """D_iw_max = U / (p_w * C_i^delay), indexed by flight_id x scenario_name.

    Because all objective terms are non-negative (p_w > 0, C_i^can > 0,
    C_i^delay > 0, C^penalty > 0, y_i, d_iw, e_iw >= 0), any optimal solution
    has objective <= U, so p_w * C_i^delay * d_iw <= U.

    Mathematical qualification: these bounds preserve at least one optimal
    solution (indeed every optimal solution); they do NOT preserve every
    higher-cost feasible solution with objective > U."""
    if not retained_scenarios:
        raise MilpInputError("Cannot compute delay upper bounds for an empty scenario set.")

    for sc in retained_scenarios:
        w = float(sc.weight)
        if not math.isfinite(w) or w <= 0.0:
            raise MilpInputError(
                f"Retained scenario '{sc.name}' must have strictly positive finite probability, got {sc.weight!r}."
            )

    if "flight_id" not in flight_params.columns or "delay_cost_per_min_usd" not in flight_params.columns:
        raise MilpInputError("flight_params must contain 'flight_id' and 'delay_cost_per_min_usd'.")

    delay_costs = flight_params.set_index("flight_id")["delay_cost_per_min_usd"]
    if delay_costs.isna().any() or not delay_costs.map(math.isfinite).all() or (delay_costs <= 0).any():
        raise MilpInputError("delay_cost_per_min_usd (C_i^delay) must be finite and strictly positive for every flight.")

    U = compute_objective_upper_bound(flight_params) if objective_upper_bound_usd is None else float(objective_upper_bound_usd)
    if not math.isfinite(U) or U <= 0.0:
        raise MilpInputError(f"Objective upper bound U must be finite and strictly positive, got {U!r}.")

    data = {
        sc.name: U / (float(sc.weight) * delay_costs)
        for sc in retained_scenarios
    }
    df = pd.DataFrame(data, index=delay_costs.index)
    df.index.name = "flight_id"
    return df


def compute_turnaround_big_m(
    s_i_arr_min: float, s_j_dep_min: float, r_ijk_min: float, d_max_iw_min: float
) -> float:
    """M_ijkw = max(0, D_iw_max + S_i^arr + R_ijk - S_j^dep).

    Scenario-specific turnaround Big-M derived under the soft-threshold
    formulation using the objective-derived bound D_iw_max = U / (p_w * C_i^delay).
    M_ijkw must be large enough that the turnaround constraint (C8) is
    automatically satisfied whenever z_ijk = 0 for every d_iw in [0, D_iw_max]
    and d_jw >= 0:
        M_ijkw >= max(d_iw) + S_i^arr + R_ijk - S_j^dep - min(d_jw)
    with max(d_iw) = D_iw_max and min(d_jw) = 0.

    This is a pure formula utility: it takes scalar inputs for one
    candidate arc (i,j,k) and scenario w, and does not require the sequencing
    arc set A_k, which remains Milestone 2 (solver) scope."""
    return max(0.0, d_max_iw_min + s_i_arr_min - s_j_dep_min + r_ijk_min)


def compute_initial_availability_big_m(
    o_k_min: float, r_ik_start_min: float, s_i_dep_min: float
) -> float:
    """M_ik^start = max(0, O_k + R_ik^start - S_i^dep).

    UNCHANGED by the objective-derived delay bound: this derivation only
    relies on d_i_omega's LOWER bound (0), not its upper bound, so
    D_iw_max has no bearing on this one."""
    return max(0.0, o_k_min + r_ik_start_min - s_i_dep_min)


def timestamps_to_minutes_from_operating_midnight(
    timestamps: pd.Series,
    reference_midnight_utc: pd.Timestamp | None = None,
) -> pd.Series:
    """Convert UTC-aware timestamps to float minutes relative to operating-date UTC midnight."""
    if not pd.api.types.is_datetime64_any_dtype(timestamps):
        raise MilpInputError("Timestamps must be a datetime dtype.")
    if timestamps.dt.tz is None or str(timestamps.dt.tz) != "UTC":
        raise MilpInputError("Timestamps must be UTC-aware.")
    ref = (
        pd.Timestamp(f"{EXPECTED_OPERATING_DATE} 00:00:00", tz="UTC")
        if reference_midnight_utc is None
        else reference_midnight_utc
    )
    return (timestamps - ref).dt.total_seconds() / 60.0


def build_initial_availability_big_m_matrix(
    flights: pd.DataFrame,
    aircraft_params: pd.DataFrame,
    reference_midnight_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build M_ik^start = max(0, O_k + R_ik^start - S_i^dep) as a
    flight_id x aircraft_id DataFrame in minutes."""
    ref = (
        flights["scheduled_departure_utc"].dt.normalize().iloc[0]
        if reference_midnight_utc is None
        else reference_midnight_utc
    )
    dep_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            flights["scheduled_departure_utc"], reference_midnight_utc=ref
        ).values,
        index=flights["flight_id"],
    )
    avail_min = pd.Series(
        timestamps_to_minutes_from_operating_midnight(
            aircraft_params["initial_availability_utc"], reference_midnight_utc=ref
        ).values,
        index=aircraft_params["aircraft_id"],
    )
    prep_min = aircraft_params.set_index("aircraft_id")["prep_time_min"]

    matrix = pd.DataFrame(index=flights["flight_id"], columns=aircraft_params["aircraft_id"], dtype=float)
    for fid in flights["flight_id"]:
        s_i_dep = float(dep_min[fid])
        for ac_id in aircraft_params["aircraft_id"]:
            m_val = compute_initial_availability_big_m(
                float(avail_min[ac_id]),
                float(prep_min[ac_id]),
                s_i_dep,
            )
            if not math.isfinite(m_val) or m_val < 0.0:
                raise MilpInputError(f"Invalid initial_availability_big_m for ({fid}, {ac_id}): {m_val!r}.")
            matrix.loc[fid, ac_id] = m_val
    return matrix


# ---------------------------------------------------------------------------
# b_i_omega: REUSE the existing scenario framework; no duplicate generation
# ---------------------------------------------------------------------------

def extract_b_i_omega(scenarios: list[ScenarioSpec]) -> pd.DataFrame:
    """Flatten the EXISTING scenario_framework.ScenarioSpec list (produced
    by build_network_scenarios -- not reimplemented here) into a
    flight_id x scenario_name matrix of b_i_omega values
    (initial_delay_minutes under each scenario)."""
    data = {s.name: s.flights.set_index("flight_id")["initial_delay_minutes"] for s in scenarios}
    return pd.DataFrame(data)


def scenario_weights(scenarios: list[ScenarioSpec]) -> dict[str, float]:
    """p_omega per retained scenario."""
    return {s.name: s.weight for s in scenarios}


# ---------------------------------------------------------------------------
# Top-level assembly
# ---------------------------------------------------------------------------

@dataclass
class MilpInputs:
    flights: pd.DataFrame
    aircraft: pd.DataFrame
    flight_params: pd.DataFrame
    aircraft_params: pd.DataFrame
    model_params: dict
    compatibility_matrix: pd.DataFrame            # A_ik
    initial_location_indicator: pd.DataFrame      # g_ik
    initial_availability_big_m: pd.DataFrame      # M_ik^start, flight_id x aircraft_id (minutes)
    objective_upper_bound_usd: float              # U = sum_i C_i^can (all-cancelled incumbent)
    delay_upper_bound_min: pd.DataFrame           # D_iw_max, flight_id x retained scenario_name
    b_i_omega: pd.DataFrame                       # flight_id x retained scenario_name
    scenario_weights: dict[str, float]            # retained scenario_name -> p_omega


def assemble_milp_inputs(ml_predictions: pd.DataFrame, *, delay_floors=None) -> MilpInputs:
    """Load, validate and assemble every MILP v1.0 input parameter approved
    for Milestone 1. Does NOT build or solve the MILP, and does NOT modify
    the existing heuristic optimizer -- both are explicitly out of scope
    for this milestone.

    Public entrypoint, unchanged: loads the five input sources through this
    module's loader functions and delegates to
    `assemble_milp_inputs_from_data`."""
    flights = load_flights()
    if delay_floors:
        if set(delay_floors) - set(flights.flight_id) or any(
            type(v) is not int or not 1 <= v <= 1440 for v in delay_floors.values()
        ):
            raise MilpInputError("Invalid flight or departure delay floor")
        floors = flights.flight_id.map(delay_floors).fillna(0).astype(int)
        flights["initial_delay_minutes"] = flights.initial_delay_minutes.clip(lower=floors)
    return assemble_milp_inputs_from_data(
        ml_predictions,
        flights=flights,
        aircraft=load_aircraft(),
        flight_params=load_milp_flight_params(),
        aircraft_params=load_milp_aircraft_params(),
        model_params=load_milp_model_params(),
    )


def assemble_milp_inputs_from_data(
    ml_predictions: pd.DataFrame,
    *,
    flights: pd.DataFrame,
    aircraft: pd.DataFrame,
    flight_params: pd.DataFrame,
    aircraft_params: pd.DataFrame,
    model_params: dict,
) -> MilpInputs:
    """Same validation and assembly as `assemble_milp_inputs`, but from
    EXPLICITLY supplied data instead of the module's file loaders. This lets
    callers (e.g. penalty-sensitivity rebuilds) vary a parameter without
    monkeypatching module-level loader functions.

    The supplied objects are deep-copied first, so the caller's data is never
    mutated or aliased by the returned MilpInputs."""
    flights = flights.copy(deep=True)
    aircraft = aircraft.copy(deep=True)
    flight_params = flight_params.copy(deep=True)
    aircraft_params = aircraft_params.copy(deep=True)
    model_params = copy.deepcopy(model_params)

    validate_operating_date(flights)
    validate_utc_timestamps(flights, ["scheduled_departure_utc", "scheduled_arrival_utc"])
    validate_aircraft_params(aircraft, aircraft_params)
    validate_flight_params(flights, flight_params, aircraft)
    validate_model_params(model_params)
    validate_penalty_ordering(flight_params, model_params)
    validate_initial_location_consistency(aircraft, flights)

    A_ik = build_compatibility_matrix(flights, aircraft, flight_params)
    validate_compatibility_matrix(A_ik, flights, aircraft)
    g_ik = build_initial_location_indicator(flights, aircraft)
    initial_availability_big_m = build_initial_availability_big_m_matrix(flights, aircraft_params)

    scenarios = build_network_scenarios(flights, ml_predictions)  # REUSED, not duplicated
    retained_scenarios = validate_and_filter_scenarios(scenarios)
    b_i_omega = extract_b_i_omega(retained_scenarios)
    weights = scenario_weights(retained_scenarios)

    objective_upper_bound = compute_objective_upper_bound(flight_params)
    delay_upper_bound = compute_objective_delay_upper_bounds(
        flight_params, retained_scenarios, objective_upper_bound_usd=objective_upper_bound
    )

    return MilpInputs(
        flights=flights,
        aircraft=aircraft,
        flight_params=flight_params,
        aircraft_params=aircraft_params,
        model_params=model_params,
        compatibility_matrix=A_ik,
        initial_location_indicator=g_ik,
        initial_availability_big_m=initial_availability_big_m,
        objective_upper_bound_usd=objective_upper_bound,
        delay_upper_bound_min=delay_upper_bound,
        b_i_omega=b_i_omega,
        scenario_weights=weights,
    )


def main():
    """Milestone 1 smoke run: assemble and print a summary. Does NOT solve
    anything.

    ML PREDICTIONS USED HERE ARE ILLUSTRATIVE PLACEHOLDERS ONLY (a flat
    delay_probability=0.3, cancellation_probability=0.02 for every
    flight) -- NOT real DisruptionPredictor model output. Scripts that
    need real ML output (e.g. the existing run_ml_to_recovery_demo.py)
    remain unchanged and are not touched by this module."""
    flights = load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": flights["flight_id"],
        "delay_probability": 0.3,          # ILLUSTRATIVE placeholder, not a real model prediction
        "cancellation_probability": 0.02,  # ILLUSTRATIVE placeholder, not a real model prediction
    })
    inputs = assemble_milp_inputs(ml_predictions)

    print("=== MILP v1.0 MILESTONE 1: INPUT ASSEMBLY ===")
    print("(ML predictions below are ILLUSTRATIVE placeholders, not real model output)")
    print(f"Flights: {len(inputs.flights)} | Aircraft: {len(inputs.aircraft)}")
    print(f"Currency: {inputs.model_params['currency']}")
    print(f"Excess-delay penalty: ${inputs.model_params['excess_delay_penalty_per_min_usd']}/min "
          f"(SYNTHETIC -- see milp_model_params.json)")
    print("\nCompatibility matrix A_ik:")
    print(inputs.compatibility_matrix)
    print(f"\nObjective upper bound U (all-cancelled incumbent): ${inputs.objective_upper_bound_usd:,.2f}")
    print("Objective-derived delay upper bound D_iw_max (minutes, head):")
    print(inputs.delay_upper_bound_min.head())
    print("\nScenario weights (p_omega):")
    for name, w in inputs.scenario_weights.items():
        print(f"  {name}: {w:.4f}")
    print(f"\nWeights sum to 1.0: {abs(sum(inputs.scenario_weights.values()) - 1.0) < 1e-6}")


if __name__ == "__main__":
    main()
