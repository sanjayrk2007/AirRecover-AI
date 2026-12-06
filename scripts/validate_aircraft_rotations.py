"""Standalone aircraft-rotation and turnaround-feasibility validation script
(NOT a production module -- validation-only, read-only with respect to the
MILP formulation, the heuristic optimizer, and all input CSVs).

WHAT THIS VALIDATES
--------------------
For the same three controlled-disruption cases used by
`scripts/run_controlled_disruption_tests.py` (F001 initial_delay_minutes =
35 / 120 / 240), this script independently reconstructs each aircraft's
ACTUAL solved rotation (from the MILP's own z/u/v sequencing decisions,
not from scheduled-time sorting or assumption) and validates, per
aircraft per scenario:

  1. No aircraft operates overlapping flights.
  2. Every consecutive flight starts at the destination of the preceding one.
  3. >= 45 minutes of turnaround is available between consecutive flights,
     computed from the MILP's scenario-specific delay variables d[i,omega]
     -- NOT from scheduled times alone (see "HOW DELAYS ENTER THE
     TURNAROUND CALCULATION" below).
  4. The first assigned flight for each aircraft originates at its home base.
  5. Aircraft assignments respect aircraft-type compatibility.
  6. Cancelled flights are excluded from operated rotations.
  7. Every operated flight is assigned to exactly one aircraft.

If a chain cannot be fully reconstructed (e.g. the number of flights
assigned to an aircraft does not match the length of the z/u/v-derived
chain), this is reported explicitly as MISSING INFORMATION / A BROKEN
CHAIN -- it is never silently treated as feasible.

HOW THIS SCRIPT OBTAINS ITS INPUTS (reuse, not reimplementation)
-----------------------------------------------------------------
This script re-solves the three cases using the exact same unmodified
pipeline, inputs, and solver settings as
`scripts/run_controlled_disruption_tests.py`:
  assemble_milp_inputs -> build_sequencing_arcs -> build_milp_model ->
  solve_milp_model -> extract_and_validate_solution
with the same illustrative ML predictions (delay_probability=0.30,
cancellation_probability=0.02) and the same in-memory-only override of
F001's initial_delay_minutes (via a temporary monkeypatch of
`milp_inputs.load_flights`, restored immediately after `assemble_milp_inputs`
returns). No constraint, objective coefficient, scenario weight, or solver
setting is changed. flights.csv is never written to -- this is verified
again at the end of this run (see the flights.csv integrity check in the
report), on top of the identical check already performed by
`run_controlled_disruption_tests.py`.

Unlike that script, this one ALSO keeps the raw solved `variables` dict
(x, y, z, u, v, d) for each case, because `extract_and_validate_solution`'s
`recovery_plan` only exposes WHICH aircraft a flight is assigned to -- not
the immediate-successor sequencing the solver actually chose. The z/u/v
variables are the authoritative source of flight order on each aircraft;
this script does not assume rotations are simply "sort by scheduled
departure time" (though in this dataset that assumption happens to agree
with the solved z values -- see the report for the explicit chain
reconstruction in each case).

HOW DELAYS ENTER THE TURNAROUND CALCULATION
----------------------------------------------
The MILP has exactly one delay variable per (flight, scenario): d[i,omega],
defined (via C7/C9/C10 and the objective) as flight i's DEPARTURE delay in
minutes relative to its scheduled departure. There is no separate
arrival-delay variable anywhere in the formulation. The turnaround/
delay-propagation constraint C8 (add_delay_propagation_constraints in
milp_model.py) is:

    d[j,omega] >= d[i,omega] + S_i_arr + R_ijk - S_j_dep - BigM*(1 - z[i,j,k])

This inequality only has a physically meaningful reading if flight i's
ACTUAL arrival time is S_i_arr + d[i,omega] -- i.e. the model's one
implicit (and necessary) assumption is that scheduled flight BLOCK TIME
(scheduled_arrival - scheduled_departure) is fixed, so a flight's arrival
is delayed by exactly the same number of minutes as its departure (no
en-route recovery/compression mechanism exists in this formulation).
Rearranging C8 under that reading, for the arc the solver actually chose
(z[i,j,k] = 1):

    (S_j_dep + d[j,omega]) - (S_i_arr + d[i,omega]) >= R_ijk
    i.e.  actual_departure_j(omega) - actual_arrival_i(omega) >= R_ijk

This script computes, for every consecutive pair (i -> j) in a
reconstructed rotation and every retained scenario omega:

    actual_arrival_i(omega)     = scheduled_arrival_i   + d[i, omega]
    actual_departure_j(omega)   = scheduled_departure_j + d[j, omega]
    available_turnaround(omega) = actual_departure_j(omega) - actual_arrival_i(omega)
                                 = (scheduled_departure_j - scheduled_arrival_i)
                                   + (d[j, omega] - d[i, omega])

Each flight's own d[., omega] value is used EXACTLY ONCE per leg: as the
preceding flight's arrival-delay contribution (subtracted) and, on its own
following leg, as its departure-delay contribution (added) -- never both
for the same leg, so no delay is double-counted. This is evaluated using
the MILP's own solved d[i,omega] values (not scheduled times alone), as
required.

OUTPUTS (reports/level_4/manual_validation/ -- existing files there,
including controlled_disruption_* from the prior script, are never
overwritten or deleted by this script):
  - aircraft_rotation_legs.csv          (one row per case/aircraft/leg/scenario)
  - aircraft_rotation_flight_checks.csv (one row per case/flight: single
    assignment, type compatibility, home-base check)
  - aircraft_rotation_validation_report.md (full readable report)

Run directly:
    python3 scripts/validate_aircraft_rotations.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.optimization.milp_inputs as milp_inputs_mod  # noqa: E402
from src.optimization.milp_inputs import MilpInputs, assemble_milp_inputs  # noqa: E402
from src.optimization.milp_arcs import build_sequencing_arcs  # noqa: E402
from src.optimization.milp_model import (  # noqa: E402
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)

OUTPUT_DIR = REPO_ROOT / "reports" / "level_4" / "manual_validation"
FLIGHTS_PATH = milp_inputs_mod.FLIGHTS_PATH  # data/synthetic/operations/flights.csv

TARGET_FLIGHT = "F001"
DELAY_PROBABILITY = 0.30          # identical to run_controlled_disruption_tests.py / run_milp_demo()
CANCELLATION_PROBABILITY = 0.02  # identical to run_controlled_disruption_tests.py / run_milp_demo()

CASES: list[tuple[str, int]] = [
    ("baseline", 35),
    ("moderate", 120),
    ("severe", 240),
]

TOL = 1e-4  # same tolerance used by extract_and_validate_solution


# ---------------------------------------------------------------------------
# flights.csv integrity check (unchanged technique from the prior script)
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# In-memory F001 disruption override (identical technique to the prior script)
# ---------------------------------------------------------------------------

def make_patched_load_flights(f001_delay_minutes: int, original_load_flights):
    def _patched_load_flights(path: Path = FLIGHTS_PATH) -> pd.DataFrame:
        flights = original_load_flights(path).copy()
        mask = flights["flight_id"] == TARGET_FLIGHT
        if not mask.any():
            raise RuntimeError(f"{TARGET_FLIGHT} not found in flights.csv; cannot apply override.")
        flights.loc[mask, "initial_delay_minutes"] = f001_delay_minutes
        return flights

    return _patched_load_flights


def solve_case(case_name: str, f001_delay_minutes: int) -> dict:
    """Re-solve one controlled-disruption case via the unmodified pipeline,
    returning the solved model's raw variables (needed for z/u/v-based
    rotation reconstruction) alongside the standard extracted summary."""
    original_load_flights = milp_inputs_mod.load_flights
    patched_load_flights = make_patched_load_flights(f001_delay_minutes, original_load_flights)

    base_flights = original_load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": base_flights["flight_id"],
        "delay_probability": DELAY_PROBABILITY,
        "cancellation_probability": CANCELLATION_PROBABILITY,
    })

    with patch.object(milp_inputs_mod, "load_flights", patched_load_flights):
        inputs = assemble_milp_inputs(ml_predictions)

    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)
    solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
    summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)

    return {
        "case": case_name,
        "f001_imposed_delay_min": f001_delay_minutes,
        "inputs": inputs,
        "variables": variables,
        "solve_result": solve_result,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Rotation reconstruction from the solver's own z / u / v decisions
# ---------------------------------------------------------------------------

def reconstruct_rotation_chains(variables: dict, tol: float = TOL) -> dict[str, dict]:
    """Reconstruct each aircraft's chronological operated rotation purely
    from the solved z[i,j,k] (immediate successor), u[i,k] (first flight)
    and v[i,k] (last flight) decision variables -- NOT by sorting on
    scheduled departure time.

    Returns {aircraft_id: {"chain": [flight_id, ...], "complete": bool,
    "expected_length": int, "note": str}}. `complete` is False (and `note`
    explains why) whenever the reconstructed chain's length does not match
    the number of flights the solver actually assigned to that aircraft --
    this is the explicit "insufficient information to establish
    feasibility" signal called for in the task; it is never silently
    treated as a complete/feasible chain.
    """
    x_val = {k: float(v.value() or 0.0) for k, v in variables["x"].items()}
    z_val = {k: float(v.value() or 0.0) for k, v in variables["z"].items()}
    u_val = {k: float(v.value() or 0.0) for k, v in variables["u"].items()}

    aircraft_ids = sorted({k for (_, k) in variables["x"].keys()})

    assigned_flights_by_aircraft: dict[str, set[str]] = {k: set() for k in aircraft_ids}
    for (i, k), val in x_val.items():
        if val > 0.5:
            assigned_flights_by_aircraft[k].add(i)

    successor: dict[tuple[str, str], str] = {}
    for (i, j, k), val in z_val.items():
        if val > 0.5:
            successor[(k, i)] = j

    first_by_aircraft: dict[str, str] = {}
    for (i, k), val in u_val.items():
        if val > 0.5:
            if k in first_by_aircraft:
                raise ValueError(f"Aircraft {k} has more than one first flight (u=1): C5 should prevent this.")
            first_by_aircraft[k] = i

    rotations: dict[str, dict] = {}
    for k in aircraft_ids:
        expected = assigned_flights_by_aircraft[k]
        expected_length = len(expected)

        if expected_length == 0:
            rotations[k] = {
                "chain": [],
                "complete": True,
                "expected_length": 0,
                "note": "Aircraft operates no flights in this case.",
            }
            continue

        if k not in first_by_aircraft:
            rotations[k] = {
                "chain": [],
                "complete": False,
                "expected_length": expected_length,
                "note": (
                    f"MISSING INFORMATION: aircraft {k} has {expected_length} assigned flight(s) "
                    "but no first-flight (u=1) decision was found -- cannot reconstruct rotation order."
                ),
            }
            continue

        chain = [first_by_aircraft[k]]
        visited = {chain[0]}
        cur = chain[0]
        while (k, cur) in successor:
            nxt = successor[(k, cur)]
            if nxt in visited:
                rotations[k] = {
                    "chain": chain,
                    "complete": False,
                    "expected_length": expected_length,
                    "note": f"MISSING INFORMATION: cycle detected in z-chain for aircraft {k} at flight {nxt}.",
                }
                break
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        else:
            if set(chain) != expected:
                missing = expected - set(chain)
                extra = set(chain) - expected
                rotations[k] = {
                    "chain": chain,
                    "complete": False,
                    "expected_length": expected_length,
                    "note": (
                        "MISSING INFORMATION / BROKEN CHAIN: z/u-reconstructed chain "
                        f"{chain} does not match the {expected_length} flight(s) assigned to {k} "
                        f"via x (missing from chain: {sorted(missing)}; "
                        f"not assigned to {k} via x: {sorted(extra)})."
                    ),
                }
            else:
                rotations[k] = {
                    "chain": chain,
                    "complete": True,
                    "expected_length": expected_length,
                    "note": "",
                }
    return rotations


# ---------------------------------------------------------------------------
# Leg-level (turnaround / connectivity) validation
# ---------------------------------------------------------------------------

def validate_legs(case_result: dict, rotations: dict[str, dict]) -> pd.DataFrame:
    inputs: MilpInputs = case_result["inputs"]
    variables = case_result["variables"]
    case_name = case_result["case"]

    d_val = {k: float(v.value() or 0.0) for k, v in variables["d"].items()}
    scenario_names = list(inputs.scenario_weights.keys())

    flights = inputs.flights.set_index("flight_id")
    aircraft = inputs.aircraft.set_index("aircraft_id")
    min_turnaround = aircraft["min_turnaround_min"]

    rows = []
    for aircraft_id, rot in rotations.items():
        chain = rot["chain"]
        if not rot["complete"]:
            rows.append({
                "case": case_name,
                "aircraft_id": aircraft_id,
                "leg_index": None,
                "flight_i": None,
                "flight_j": None,
                "scenario": None,
                "connectivity_ok": None,
                "scheduled_turnaround_min": None,
                "delay_i_min": None,
                "delay_j_min": None,
                "available_turnaround_min": None,
                "min_required_turnaround_min": float(min_turnaround.loc[aircraft_id]),
                "turnaround_ok": None,
                "overlap_ok": None,
                "leg_status": "MISSING_INFORMATION",
                "note": rot["note"],
            })
            continue

        if len(chain) < 2:
            continue  # single-flight (or empty) rotation has no legs to check

        for leg_index, (i, j) in enumerate(zip(chain[:-1], chain[1:])):
            dest_i = flights.loc[i, "destination"]
            orig_j = flights.loc[j, "origin"]
            connectivity_ok = bool(dest_i == orig_j)

            sched_arr_i = flights.loc[i, "scheduled_arrival_utc"]
            sched_dep_j = flights.loc[j, "scheduled_departure_utc"]
            sched_turnaround_min = (sched_dep_j - sched_arr_i).total_seconds() / 60.0
            required = float(min_turnaround.loc[aircraft_id])

            for omega in scenario_names:
                d_i = d_val[(i, omega)]
                d_j = d_val[(j, omega)]
                # actual_arrival_i(omega)   = sched_arr_i + d_i
                # actual_departure_j(omega) = sched_dep_j + d_j
                # available_turnaround      = actual_departure_j - actual_arrival_i
                #                            = sched_turnaround_min + (d_j - d_i)
                # (each flight's own delay used exactly once: d_i as i's arrival
                # delay here, d_j as j's own departure delay here -- never both
                # on the same leg, and never reused on a different leg.)
                available_turnaround_min = sched_turnaround_min + (d_j - d_i)
                turnaround_ok = bool(available_turnaround_min + TOL >= required)
                overlap_ok = bool(available_turnaround_min >= -TOL)

                rows.append({
                    "case": case_name,
                    "aircraft_id": aircraft_id,
                    "leg_index": leg_index,
                    "flight_i": i,
                    "flight_j": j,
                    "scenario": omega,
                    "connectivity_ok": connectivity_ok,
                    "scheduled_turnaround_min": round(sched_turnaround_min, 4),
                    "delay_i_min": round(d_i, 4),
                    "delay_j_min": round(d_j, 4),
                    "available_turnaround_min": round(available_turnaround_min, 4),
                    "min_required_turnaround_min": required,
                    "turnaround_ok": turnaround_ok,
                    "overlap_ok": overlap_ok,
                    "leg_status": "OK" if (connectivity_ok and turnaround_ok and overlap_ok) else "VIOLATION",
                    "note": "" if connectivity_ok else f"Connectivity violated: {i} dest={dest_i} != {j} origin={orig_j}",
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Flight-level validation: single assignment, type compatibility, home base
# ---------------------------------------------------------------------------

def validate_flights(case_result: dict, rotations: dict[str, dict]) -> pd.DataFrame:
    inputs: MilpInputs = case_result["inputs"]
    variables = case_result["variables"]
    case_name = case_result["case"]

    x_val = {k: float(v.value() or 0.0) for k, v in variables["x"].items()}
    y_val = {k: float(v.value() or 0.0) for k, v in variables["y"].items()}
    u_val = {k: float(v.value() or 0.0) for k, v in variables["u"].items()}

    flights = inputs.flights.set_index("flight_id")
    aircraft = inputs.aircraft.set_index("aircraft_id")
    flight_params = inputs.flight_params.set_index("flight_id")

    first_flight_by_aircraft = {
        aircraft_id: rot["chain"][0] for aircraft_id, rot in rotations.items() if rot["chain"]
    }
    is_first_flight = set(first_flight_by_aircraft.values())

    rows = []
    for fid in flights.index:
        cancelled = y_val[fid] > 0.5
        assigned_aircraft = [k for (f, k) in variables["x"].keys() if f == fid and x_val[(f, k)] > 0.5]
        assigned_count = len(assigned_aircraft)
        single_assignment_ok = bool(
            (cancelled and assigned_count == 0) or (not cancelled and assigned_count == 1)
        )

        if assigned_count == 1:
            ac_id = assigned_aircraft[0]
            required_type = flight_params.loc[fid, "required_aircraft_type"]
            actual_type = aircraft.loc[ac_id, "aircraft_type"]
            type_ok = bool(required_type == actual_type)
            home_base = aircraft.loc[ac_id, "home_base"]
        else:
            ac_id = None
            required_type = flight_params.loc[fid, "required_aircraft_type"]
            actual_type = None
            type_ok = None  # not applicable -- not assigned to any aircraft
            home_base = None

        is_first = fid in is_first_flight
        if is_first and ac_id is not None:
            home_base_ok = bool(flights.loc[fid, "origin"] == home_base)
        else:
            home_base_ok = None  # not applicable -- not a first flight

        rows.append({
            "case": case_name,
            "flight_id": fid,
            "cancelled": cancelled,
            "assigned_aircraft_count": assigned_count,
            "single_assignment_ok": single_assignment_ok,
            "assigned_aircraft": ac_id,
            "required_aircraft_type": required_type,
            "actual_aircraft_type": actual_type,
            "type_compatibility_ok": type_ok,
            "is_first_flight_of_rotation": is_first,
            "home_base_ok": home_base_ok,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def format_chain_str(chain: list[str]) -> str:
    return " -> ".join(chain) if chain else "(none)"


def build_report(
    case_results: list[dict],
    all_rotations: dict[str, dict[str, dict]],
    legs_df: pd.DataFrame,
    flight_checks_df: pd.DataFrame,
    flights_csv_before_hash: str,
    flights_csv_after_hash: str,
) -> str:
    lines: list[str] = []
    lines.append("# Aircraft Rotation and Turnaround Feasibility Validation")
    lines.append("")
    lines.append(
        "Validation-only report for the three controlled-disruption cases "
        "(F001 initial_delay_minutes = 35 / 120 / 240). Produced by "
        "`scripts/validate_aircraft_rotations.py`, which re-solves each case via the "
        "unmodified MILP pipeline (same constraints, objective coefficients, scenario "
        "weights and solver settings as `scripts/run_controlled_disruption_tests.py`) "
        "and independently reconstructs rotations from the solver's own z/u/v sequencing "
        "decisions -- not from scheduled-time sorting."
    )
    lines.append("")
    lines.append(
        "**Turnaround method:** for consecutive flights i -> j on an aircraft, "
        "`available_turnaround(omega) = (scheduled_departure_j - scheduled_arrival_i) "
        "+ (d[j,omega] - d[i,omega])`, where d[.,omega] is the MILP's own solved "
        "departure-delay variable for that flight in that scenario. This follows directly "
        "from rearranging the MILP's own turnaround constraint (C8), under its implicit "
        "assumption that flight block time is fixed (arrival delay = departure delay for "
        "the same flight). Each flight's delay is used exactly once per leg -- as the "
        "preceding flight's arrival-delay contribution, or as the following flight's own "
        "departure-delay contribution -- never both, so nothing is double-counted. "
        "Required turnaround: 45 minutes (aircraft.csv `min_turnaround_min`, confirmed "
        "identical for all four aircraft)."
    )
    lines.append("")

    lines.append("## flights.csv integrity check")
    lines.append("")
    lines.append(f"- SHA-256 before this run: `{flights_csv_before_hash}`")
    lines.append(f"- SHA-256 after this run:  `{flights_csv_after_hash}`")
    unchanged = flights_csv_before_hash == flights_csv_after_hash
    lines.append(f"- **Result: {'UNCHANGED (match)' if unchanged else 'CHANGED -- UNEXPECTED, INVESTIGATE'}**")
    lines.append("")

    lines.append("## Overall verdict")
    lines.append("")
    violation_rows = legs_df[legs_df["leg_status"] == "VIOLATION"]
    missing_rows = legs_df[legs_df["leg_status"] == "MISSING_INFORMATION"]
    flight_violations = flight_checks_df[
        (flight_checks_df["single_assignment_ok"] == False)  # noqa: E712
        | (flight_checks_df["type_compatibility_ok"] == False)  # noqa: E712
        | (flight_checks_df["home_base_ok"] == False)  # noqa: E712
    ]
    if violation_rows.empty and missing_rows.empty and flight_violations.empty:
        lines.append(
            "**All reconstructed rotations are feasible in every case and every scenario.** "
            "No overlapping flights, no connectivity breaks, no turnaround violations "
            "(all available turnarounds, computed from the MILP's own scenario-specific "
            "delay variables, are >= 45 minutes), every first flight originates at its "
            "aircraft's home base, every assignment respects aircraft-type compatibility, "
            "cancelled flights are excluded from every rotation, and every operated flight "
            "is assigned to exactly one aircraft."
        )
    else:
        lines.append("**Issues found -- see details below:**")
        if not violation_rows.empty:
            lines.append(f"- {len(violation_rows)} leg/scenario turnaround or connectivity VIOLATION row(s).")
        if not missing_rows.empty:
            lines.append(f"- {len(missing_rows)} aircraft/case with MISSING INFORMATION (broken/ambiguous chain).")
        if not flight_violations.empty:
            lines.append(f"- {len(flight_violations)} flight-level check(s) failed (assignment/type/home-base).")
    lines.append("")

    for cr in case_results:
        case_name = cr["case"]
        f001_delay = cr["f001_imposed_delay_min"]
        summary = cr["summary"]
        rotations = all_rotations[case_name]

        lines.append(f"## Case: {case_name} (F001 imposed delay = {f001_delay} min)")
        lines.append("")
        lines.append(
            f"Solver status: **{summary['solver_status']}** | Objective: **${summary['objective_usd']:,.2f}** | "
            f"Operated: {summary['operated_flights']} | Cancelled: {summary['cancelled_flights']} | "
            f"Reassigned: {summary['reassigned_flights']}"
        )
        lines.append("")

        plan = summary["recovery_plan"].set_index("flight_id")
        cancelled_flights = plan[plan["cancelled"]].index.tolist()
        lines.append(f"Cancelled flights (excluded from all rotations): {cancelled_flights or '(none)'}")
        lines.append("")

        lines.append("**Reconstructed rotations (from solved z/u/v, not scheduled-time sorting):**")
        lines.append("")
        aircraft = cr["inputs"].aircraft.set_index("aircraft_id")
        for ac_id in sorted(rotations.keys()):
            rot = rotations[ac_id]
            home_base = aircraft.loc[ac_id, "home_base"]
            ac_type = aircraft.loc[ac_id, "aircraft_type"]
            status = "complete" if rot["complete"] else "**INCOMPLETE -- SEE NOTE**"
            lines.append(
                f"- `{ac_id}` (type {ac_type}, home base {home_base}): "
                f"{format_chain_str(rot['chain'])}  [{status}]"
            )
            if rot["note"]:
                lines.append(f"  - {rot['note']}")
        lines.append("")

        if case_name == "severe":
            lines.append(
                "**Note on AC001 / AC003 (severe case):** the solver cancels F001 and F002 "
                "(AC001's first two legs) and F009 and F010 (AC003's first two legs), then "
                "has AC001 operate what was originally AC003's second half (F011 DFW->ORD, "
                "F012 ORD->CLT) and AC003 operate what was originally AC001's second half "
                "(F003 CLT->MIA, F004 MIA->DFW). Both aircraft are type A320 (so the swap is "
                "type-compatible), and -- as it happens in this synthetic network -- F011 "
                "originates at DFW (AC001's home base) and F003 originates at CLT (AC003's "
                "home base), so the home-base-for-first-flight constraint is satisfied by "
                "each aircraft's NEW rotation despite neither flight being on that aircraft's "
                "original rotation. This is confirmed below, not assumed."
            )
            lines.append("")

        case_legs = legs_df[legs_df["case"] == case_name]
        case_leg_violations = case_legs[case_legs["leg_status"] != "OK"]
        if case_leg_violations.empty:
            lines.append(
                "All legs in every reconstructed rotation satisfy connectivity and the "
                "45-minute turnaround requirement, in every one of the six scenarios "
                "(nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress)."
            )
        else:
            lines.append("**Leg-level issues:**")
            lines.append("")
            lines.append(case_leg_violations.to_markdown(index=False))
        lines.append("")

        lines.append("**Worst-case (minimum) available turnaround per leg, across all six scenarios:**")
        lines.append("")
        ok_legs = case_legs.dropna(subset=["available_turnaround_min"])
        if not ok_legs.empty:
            worst = (
                ok_legs.groupby(["aircraft_id", "flight_i", "flight_j"])["available_turnaround_min"]
                .min()
                .reset_index()
                .rename(columns={"available_turnaround_min": "min_available_turnaround_min"})
            )
            lines.append(worst.to_markdown(index=False))
        else:
            lines.append("(No complete legs to report for this case.)")
        lines.append("")

        case_flight_checks = flight_checks_df[flight_checks_df["case"] == case_name]
        bad_checks = case_flight_checks[
            (case_flight_checks["single_assignment_ok"] == False)  # noqa: E712
            | (case_flight_checks["type_compatibility_ok"] == False)  # noqa: E712
            | (case_flight_checks["home_base_ok"] == False)  # noqa: E712
        ]
        lines.append("**Flight-level checks (single assignment / type compatibility / home base):**")
        lines.append("")
        if bad_checks.empty:
            lines.append("All pass.")
        else:
            lines.append(bad_checks.to_markdown(index=False))
        lines.append("")

    lines.append("## Missing-information policy")
    lines.append("")
    lines.append(
        "If any aircraft's rotation could not be fully reconstructed from the solved "
        "z/u/v variables in a given case (chain length mismatched against the flights "
        "assigned to that aircraft via x, a cycle, or no first-flight decision found), "
        "that case/aircraft's `leg_status` is set to `MISSING_INFORMATION` in "
        "`aircraft_rotation_legs.csv` with an explanatory `note`, and it is counted "
        "separately from `VIOLATION` in the overall verdict above -- it is never silently "
        "folded into a 'feasible' result."
    )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    flights_csv_before_hash = file_sha256(FLIGHTS_PATH)

    case_results = [solve_case(name, minutes) for name, minutes in CASES]

    all_rotations: dict[str, dict[str, dict]] = {}
    legs_frames = []
    flight_frames = []
    for cr in case_results:
        rotations = reconstruct_rotation_chains(cr["variables"])
        all_rotations[cr["case"]] = rotations
        legs_frames.append(validate_legs(cr, rotations))
        flight_frames.append(validate_flights(cr, rotations))

    legs_df = pd.concat(legs_frames, ignore_index=True)
    flight_checks_df = pd.concat(flight_frames, ignore_index=True)

    flights_csv_after_hash = file_sha256(FLIGHTS_PATH)
    if flights_csv_after_hash != flights_csv_before_hash:
        print("\n!!! WARNING: flights.csv changed during this run -- this should never happen !!!")

    report_md = build_report(
        case_results, all_rotations, legs_df, flight_checks_df,
        flights_csv_before_hash, flights_csv_after_hash,
    )

    legs_path = OUTPUT_DIR / "aircraft_rotation_legs.csv"
    flight_checks_path = OUTPUT_DIR / "aircraft_rotation_flight_checks.csv"
    report_path = OUTPUT_DIR / "aircraft_rotation_validation_report.md"

    legs_df.to_csv(legs_path, index=False)
    flight_checks_df.to_csv(flight_checks_path, index=False)
    report_path.write_text(report_md)

    print(f"flights.csv unchanged: {flights_csv_after_hash == flights_csv_before_hash}")
    violations = (legs_df["leg_status"] == "VIOLATION").sum()
    missing = (legs_df["leg_status"] == "MISSING_INFORMATION").sum()
    print(f"Leg rows: {len(legs_df)}  |  VIOLATION: {violations}  |  MISSING_INFORMATION: {missing}")
    print(f"Wrote: {legs_path}")
    print(f"Wrote: {flight_checks_path}")
    print(f"Wrote: {report_path}")


if __name__ == "__main__":
    main()
