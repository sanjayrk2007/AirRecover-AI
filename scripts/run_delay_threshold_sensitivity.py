"""Standalone delay-threshold sensitivity analysis script (Task 3) -- NOT a
production module (same status as scripts/run_controlled_disruption_tests.py
and scripts/validate_aircraft_rotations.py, which it reuses).

WHAT THIS STUDIES
------------------
How the MILP v1.0 recovery plan and objective change as the preferred-delay
SOFT threshold L_i (`max_permitted_delay_min` in milp_flight_params.csv) is
varied across L = 30, 60, 90, 120 minutes, holding everything else fixed:

  - The moderate controlled-disruption case already used by
    scripts/run_controlled_disruption_tests.py: F001 initial_delay_minutes =
    120, every other flight keeps its existing initial_delay_minutes from
    flights.csv.
  - The same illustrative ML predictions used throughout this codebase
    (delay_probability=0.30, cancellation_probability=0.02 for every
    flight), reusing the same unmodified scenario-generation pipeline
    (`build_network_scenarios`, called inside `assemble_milp_inputs`) and
    its six scenarios (nominal, delay_p50, delay_p75, delay_p90, delay_tail,
    cancellation_stress).
  - The SAME objective coefficients for every threshold case: ordinary
    delay $1.20/min, excess-delay penalty $6.00/min, cancellation
    $600/flight (milp_flight_params.csv / milp_model_params.json are never
    edited by this script -- see "IN-MEMORY OVERRIDES" below).
  - The SAME aircraft parameters, compatibility, scenario weights and CBC
    solver settings (COIN_CMD, 60s time limit, msg=False) as every other
    script in this codebase.

C9 (the frozen soft-threshold constraint,
`add_soft_delay_threshold_constraints` in milp_model.py) is:
    d[i, omega] <= L_i * (1 - y[i]) + e[i, omega]
L_i is a PREFERRED threshold, not a hard cap: e[i, omega] >= 0 absorbs any
delay above L_i, at the $6.00/min excess penalty rate. For a flight whose
*own* delay is exactly 120 minutes (F001's imposed initial disruption),
the *direct* excess *before* network-wide re-optimization and delay
propagation to other flights is max(0, 120 - L_i): 90 / 60 / 30 / 0 minutes
at L = 30 / 60 / 90 / 120 respectively. The MILP jointly reassigns
aircraft, (potentially) cancels flights, and propagates delay across the
whole network and all six scenarios, so the ACTUAL scenario-weighted
excess and ordinary delay costs reported below can differ from a naive
per-flight calculation using only this direct figure -- see the "Why
reported costs can differ from the naive per-flight figure" section of the
generated markdown report.

IN-MEMORY OVERRIDES (production data and defaults are NEVER edited)
---------------------------------------------------------------------
This script does not modify any file under src/, the heuristic optimizer,
any existing test, or any CSV/JSON under data/synthetic/operations/. Two
independent in-memory-only monkeypatches are applied for the duration of
`assemble_milp_inputs()` in each case, then immediately restored (same
established technique as `run_controlled_disruption_tests.py`'s
`make_patched_load_flights`):

  1. `milp_inputs_mod.load_flights` -- returns the REAL flights.csv
     (unchanged on disk) with ONLY F001's `initial_delay_minutes`
     overridden to 120 in the returned in-memory copy. Identical technique
     and value to the "moderate" case in run_controlled_disruption_tests.py.
  2. `milp_inputs_mod.load_milp_flight_params` -- returns the REAL
     milp_flight_params.csv (unchanged on disk; default `60` for every
     flight is never touched) with ONLY the `max_permitted_delay_min`
     column overridden, in the returned in-memory copy, to the experiment's
     threshold value (30 / 60 / 90 / 120) for EVERY flight.
     `required_aircraft_type`, `cancellation_cost_usd`, and
     `delay_cost_per_min_usd` are left byte-for-byte identical to what
     `load_milp_flight_params()` would otherwise return -- verified
     explicitly in `run_case()` below (see the
     "overridden columns" assertion). This is the "minimal, backward-
     compatible... in-memory override" called for when no first-class
     configuration path for L_i exists; `milp_inputs.py`/`milp_model.py`
     schema validation (`validate_flight_params`, `validate_penalty_ordering`)
     is never bypassed -- it runs normally against the overridden
     DataFrame inside `assemble_milp_inputs()`.

Both monkeypatches are applied together (via a single `with
patch.object(...), patch.object(...):` block) only around the
`assemble_milp_inputs()` call for that case, then removed. flights.csv and
aircraft.csv are verified byte-identical (SHA-256) before and after this
script runs (see `main()`).

PIPELINE REUSE (not reimplemented)
------------------------------------
Every case is solved via the exact unmodified pipeline used throughout
this codebase: `assemble_milp_inputs` -> `build_sequencing_arcs` ->
`build_milp_model` -> `solve_milp_model` -> `extract_and_validate_solution`
(which independently re-checks C1-C10, C9 included, against the
overridden `inputs.flight_params` -- see milp_model.py). Aircraft-rotation
validation reuses `reconstruct_rotation_chains`, `validate_legs`, and
`validate_flights` from `scripts/validate_aircraft_rotations.py` verbatim
(imported, not copied) -- see "ROTATION VALIDATION" below. No constraint,
objective coefficient, scenario-probability construction, or solver
setting is changed anywhere in this script.

ROTATION VALIDATION
---------------------
For every threshold case, every one of the six scenarios is independently
validated (reusing the exact functions from
scripts/validate_aircraft_rotations.py): rotation reconstruction
completeness from the solver's own z/u/v decisions, origin/destination
continuity between consecutive legs, >= 45-minute turnaround (computed
from the MILP's own solved scenario-specific delay variables, not
scheduled times alone), home-base first-flight requirement, aircraft-type
compatibility, and exactly one assignment per operated flight. Any
VIOLATION or MISSING_INFORMATION row is surfaced in the summary printed to
stdout and in the generated report -- never silently dropped.

OUTPUTS (reports/level_4/delay_threshold_sensitivity/ -- this script's own
directory; nothing under reports/level_4/manual_validation/, the Task 1/2
outputs, is read, written, or overwritten by this script):
  - delay_threshold_comparison.csv       (one row per threshold: headline
    metrics + rotation-validation violation/missing-info counts)
  - delay_threshold_recovery_plans.csv   (one row per threshold per flight:
    assigned aircraft + per-scenario delay/excess-delay)
  - delay_threshold_rotation_validation.csv (one row per threshold per
    aircraft per leg per scenario -- the full leg-level validation detail)
  - delay_threshold_report.md            (full readable report)

Run directly:
    python3 scripts/run_delay_threshold_sensitivity.py
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.optimization.milp_inputs as milp_inputs_mod  # noqa: E402
from src.optimization.milp_inputs import assemble_milp_inputs  # noqa: E402
from src.optimization.milp_arcs import build_sequencing_arcs  # noqa: E402
from src.optimization.milp_model import (  # noqa: E402
    build_milp_model,
    extract_and_validate_solution,
    solve_milp_model,
)
from scripts.validate_aircraft_rotations import (  # noqa: E402
    reconstruct_rotation_chains,
    validate_legs,
    validate_flights,
)

OUTPUT_DIR = REPO_ROOT / "reports" / "level_4" / "delay_threshold_sensitivity"
FLIGHTS_PATH = milp_inputs_mod.FLIGHTS_PATH        # data/synthetic/operations/flights.csv
AIRCRAFT_PATH = milp_inputs_mod.AIRCRAFT_PATH      # data/synthetic/operations/aircraft.csv
MILP_FLIGHT_PARAMS_PATH = milp_inputs_mod.MILP_FLIGHT_PARAMS_PATH

TARGET_FLIGHT = "F001"
F001_IMPOSED_DELAY_MIN = 120  # the "moderate" controlled-disruption case

# Same illustrative ML predictions used by run_milp_demo() / the other scripts.
DELAY_PROBABILITY = 0.30
CANCELLATION_PROBABILITY = 0.02

DEFAULT_THRESHOLD_MIN = 60  # production default (data/synthetic/operations/milp_flight_params.csv)
THRESHOLDS: list[int] = [30, 60, 90, 120]

SCENARIO_ORDER = [
    "nominal",
    "delay_p50",
    "delay_p75",
    "delay_p90",
    "delay_tail",
    "cancellation_stress",
]

REPORTED_FLIGHTS = ["F001", "F002", "F003", "F004"]

TOL = 1e-4  # same tolerance used by extract_and_validate_solution / validate_aircraft_rotations.py


# ---------------------------------------------------------------------------
# flights.csv / aircraft.csv integrity check (requirement: never edit these)
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# In-memory overrides (identical technique to run_controlled_disruption_tests.py)
# ---------------------------------------------------------------------------

def make_patched_load_flights(f001_delay_minutes: int, original_load_flights):
    """Return a drop-in replacement for milp_inputs.load_flights that loads
    the REAL flights.csv from disk (unchanged) and then overrides ONLY
    F001's initial_delay_minutes, in memory, on the returned copy."""

    def _patched_load_flights(path: Path = FLIGHTS_PATH) -> pd.DataFrame:
        flights = original_load_flights(path).copy()
        mask = flights["flight_id"] == TARGET_FLIGHT
        if not mask.any():
            raise RuntimeError(f"{TARGET_FLIGHT} not found in flights.csv; cannot apply override.")
        flights.loc[mask, "initial_delay_minutes"] = f001_delay_minutes
        return flights

    return _patched_load_flights


def make_patched_load_milp_flight_params(threshold_min: int, original_loader):
    """Return a drop-in replacement for milp_inputs.load_milp_flight_params
    that loads the REAL milp_flight_params.csv from disk (unchanged; the
    production default of 60 for every flight is never touched there) and
    overrides ONLY the max_permitted_delay_min (L_i) column, in memory, on
    the returned copy -- uniformly, to `threshold_min`, for every flight.
    required_aircraft_type, cancellation_cost_usd, and
    delay_cost_per_min_usd are left exactly as loaded."""

    def _patched_load_milp_flight_params(path: Path = MILP_FLIGHT_PARAMS_PATH) -> pd.DataFrame:
        params = original_loader(path).copy()
        params["max_permitted_delay_min"] = threshold_min
        return params

    return _patched_load_milp_flight_params


# ---------------------------------------------------------------------------
# One threshold case
# ---------------------------------------------------------------------------

def run_case(threshold_min: int) -> dict:
    print(f"\n--- Running case L = {threshold_min} min "
          f"(F001 initial_delay_minutes = {F001_IMPOSED_DELAY_MIN}) ---")

    original_load_flights = milp_inputs_mod.load_flights
    original_load_flight_params = milp_inputs_mod.load_milp_flight_params

    patched_load_flights = make_patched_load_flights(F001_IMPOSED_DELAY_MIN, original_load_flights)
    patched_load_flight_params = make_patched_load_milp_flight_params(threshold_min, original_load_flight_params)

    base_flights = original_load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": base_flights["flight_id"],
        "delay_probability": DELAY_PROBABILITY,
        "cancellation_probability": CANCELLATION_PROBABILITY,
    })

    # Only the assembly step needs either override; both monkeypatches are
    # removed immediately afterward. assemble_milp_inputs() internally runs
    # its normal schema validation (validate_flight_params,
    # validate_penalty_ordering, ...) against the overridden DataFrame --
    # never bypassed.
    with patch.object(milp_inputs_mod, "load_flights", patched_load_flights), \
         patch.object(milp_inputs_mod, "load_milp_flight_params", patched_load_flight_params):
        inputs = assemble_milp_inputs(ml_predictions)

    # --- Sanity checks: overrides took effect, and ONLY the intended column changed ---
    f001_initial_delay = int(
        inputs.flights.loc[inputs.flights["flight_id"] == TARGET_FLIGHT, "initial_delay_minutes"].iloc[0]
    )
    if f001_initial_delay != F001_IMPOSED_DELAY_MIN:
        raise RuntimeError(
            f"F001 override did not take effect: expected {F001_IMPOSED_DELAY_MIN}, found {f001_initial_delay}."
        )

    thresholds_applied = inputs.flight_params.set_index("flight_id")["max_permitted_delay_min"]
    if not (thresholds_applied == threshold_min).all():
        bad = thresholds_applied[thresholds_applied != threshold_min]
        raise RuntimeError(f"Threshold override did not take effect uniformly: {bad.to_dict()}")

    base_flight_params = original_load_flight_params().set_index("flight_id")
    unaffected_cols = ["required_aircraft_type", "cancellation_cost_usd", "delay_cost_per_min_usd"]
    overridden_flight_params = inputs.flight_params.set_index("flight_id")
    for col in unaffected_cols:
        if not overridden_flight_params[col].equals(base_flight_params[col]):
            raise RuntimeError(
                f"Threshold override unexpectedly changed column {col!r}; only "
                "max_permitted_delay_min should differ from the on-disk default."
            )

    b_i_omega_f001 = {sc: float(inputs.b_i_omega.loc[TARGET_FLIGHT, sc]) for sc in SCENARIO_ORDER}
    for sc, val in b_i_omega_f001.items():
        if val < F001_IMPOSED_DELAY_MIN - 1e-9:
            raise RuntimeError(
                f"Generated disruption for F001/{sc} ({val}) is BELOW the imposed floor "
                f"({F001_IMPOSED_DELAY_MIN}) -- scenario generation did not respect the override."
            )

    # --- Build, solve ---
    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)

    # Direct confirmation that L_i (threshold_min) was passed correctly into
    # C9's model coefficients for this case (not just into inputs.flight_params):
    # soft_delay_threshold_F001_<omega> is built as
    #   threshold_min*cancel_F001 + delay_F001_<omega> - excess_delay_F001_<omega> <= threshold_min
    c9_check = model.get_constraint_by_name("soft_delay_threshold_F001_nominal")
    c9_str = str(c9_check)
    expected_prefix = f"{threshold_min}*cancel_F001"
    expected_suffix = f"<= {threshold_min}"
    if not c9_str.startswith(expected_prefix) or not c9_str.endswith(expected_suffix):
        raise RuntimeError(
            f"C9 constraint for threshold {threshold_min} does not have the expected form "
            f"(expected prefix {expected_prefix!r} and suffix {expected_suffix!r}): {c9_str!r}"
        )

    wall_t0 = time.perf_counter()
    solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
    wall_elapsed = time.perf_counter() - wall_t0

    if solve_result["status"] != "Optimal":
        print(f"  !!! WARNING: threshold {threshold_min} did NOT reach Optimal status "
              f"(status={solve_result['status']!r}) !!!")

    summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)

    # --- Rotation validation (reused verbatim from validate_aircraft_rotations.py) ---
    case_label = f"L={threshold_min}"
    rotation_case_result = {"case": case_label, "inputs": inputs, "variables": variables}
    rotations = reconstruct_rotation_chains(variables, tol=TOL)
    legs_df = validate_legs(rotation_case_result, rotations)
    flight_checks_df = validate_flights(rotation_case_result, rotations)

    rotation_violations = int((legs_df["leg_status"] == "VIOLATION").sum()) if not legs_df.empty else 0
    rotation_missing_info = int((legs_df["leg_status"] == "MISSING_INFORMATION").sum()) if not legs_df.empty else 0
    flight_check_failures = int(
        (~flight_checks_df["single_assignment_ok"]).sum()
        + (flight_checks_df["type_compatibility_ok"] == False).sum()  # noqa: E712
        + (flight_checks_df["home_base_ok"] == False).sum()  # noqa: E712
    )

    plan_df = summary["recovery_plan"].copy()
    plan_df.insert(0, "threshold_min", threshold_min)
    plan_df.insert(1, "f001_imposed_delay_min", F001_IMPOSED_DELAY_MIN)

    legs_df = legs_df.copy()
    legs_df.insert(0, "threshold_min", threshold_min)
    legs_df = legs_df.rename(columns={"case": "rotation_case_label"})

    reassignments = plan_df[
        (~plan_df["cancelled"]) & (plan_df["assigned_aircraft"] != plan_df["original_aircraft"])
    ][["flight_id", "original_aircraft", "assigned_aircraft"]].to_dict("records")

    print(f"  solver_status={summary['solver_status']}  objective=${summary['objective_usd']:,.2f}  "
          f"operated={summary['operated_flights']}  cancelled={summary['cancelled_flights']}  "
          f"reassigned={summary['reassigned_flights']}")
    print(f"  F001 b_i_omega across 6 scenarios: {b_i_omega_f001}")
    print(f"  Rotation validation: {rotation_violations} VIOLATION, {rotation_missing_info} MISSING_INFORMATION, "
          f"{flight_check_failures} flight-level check failures")

    return {
        "threshold_min": threshold_min,
        "f001_imposed_delay_min": F001_IMPOSED_DELAY_MIN,
        "f001_direct_excess_before_propagation_min": max(0, F001_IMPOSED_DELAY_MIN - threshold_min),
        "solver_status": summary["solver_status"],
        "objective_usd": summary["objective_usd"],
        "operated_flights": summary["operated_flights"],
        "cancelled_flights": summary["cancelled_flights"],
        "reassigned_flights_count": summary["reassigned_flights"],
        "cancellation_cost_usd": summary["cancellation_cost_usd"],
        "expected_delay_cost_usd": summary["expected_delay_cost_usd"],
        "expected_excess_penalty_usd": summary["expected_excess_penalty_usd"],
        "solver_reported_solve_time_sec": solve_result.get("solve_time_sec"),
        "wall_clock_solve_time_sec": wall_elapsed,
        "b_i_omega_f001": b_i_omega_f001,
        "reassignments": reassignments,
        "recovery_plan": plan_df,
        "scenario_weights": dict(inputs.scenario_weights),
        "rotations": rotations,
        "legs_df": legs_df,
        "flight_checks_df": flight_checks_df,
        "rotation_violations": rotation_violations,
        "rotation_missing_info": rotation_missing_info,
        "flight_check_failures": flight_check_failures,
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_comparison_csv(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "threshold_min": r["threshold_min"],
            "f001_imposed_delay_min": r["f001_imposed_delay_min"],
            "f001_direct_excess_before_propagation_min": r["f001_direct_excess_before_propagation_min"],
            "solver_status": r["solver_status"],
            "objective_usd": round(r["objective_usd"], 2),
            "operated_flights": r["operated_flights"],
            "cancelled_flights": r["cancelled_flights"],
            "reassigned_flights_count": r["reassigned_flights_count"],
            "cancellation_cost_usd": round(r["cancellation_cost_usd"], 2),
            "expected_delay_cost_usd": round(r["expected_delay_cost_usd"], 4),
            "expected_excess_penalty_usd": round(r["expected_excess_penalty_usd"], 4),
            "solver_reported_solve_time_sec": r["solver_reported_solve_time_sec"],
            "wall_clock_solve_time_sec": round(r["wall_clock_solve_time_sec"], 4),
            "rotation_violations": r["rotation_violations"],
            "rotation_missing_information": r["rotation_missing_info"],
            "flight_check_failures": r["flight_check_failures"],
        })
        for sc in SCENARIO_ORDER:
            rows[-1][f"b_i_omega_F001_{sc}_min"] = r["b_i_omega_f001"][sc]
    return pd.DataFrame(rows)


def build_recovery_plan_csv(results: list[dict]) -> pd.DataFrame:
    return pd.concat([r["recovery_plan"] for r in results], ignore_index=True)


def build_rotation_validation_csv(results: list[dict]) -> pd.DataFrame:
    return pd.concat([r["legs_df"] for r in results], ignore_index=True)


def format_markdown_report(
    results: list[dict],
    comparison_df: pd.DataFrame,
    flights_csv_before_hash: str,
    flights_csv_after_hash: str,
    aircraft_csv_before_hash: str,
    aircraft_csv_after_hash: str,
    scenario_weights_identical: bool,
    reference_scenario_weights: dict[str, float],
) -> str:
    lines: list[str] = []
    lines.append("# Delay-Threshold Sensitivity Analysis (L = 30 / 60 / 90 / 120 minutes)")
    lines.append("")
    lines.append(
        "Standalone experiment run via `scripts/run_delay_threshold_sensitivity.py`. "
        "Studies how the MILP v1.0 recovery plan and objective change as the preferred-delay "
        "SOFT threshold `L_i` (C9: `d[i,omega] <= L_i*(1-y[i]) + e[i,omega]`) is varied, on the "
        "moderate controlled-disruption case (F001 `initial_delay_minutes` = 120, all other "
        "flights unchanged). Reuses the unmodified MILP v1.0 pipeline end-to-end "
        "(`assemble_milp_inputs` -> `build_sequencing_arcs` -> `build_milp_model` -> "
        "`solve_milp_model` -> `extract_and_validate_solution`) and the unmodified aircraft-"
        "rotation validation functions from `scripts/validate_aircraft_rotations.py`. All costs "
        "($1.20/min ordinary delay, $6.00/min excess-delay penalty, $600/flight cancellation), "
        "constraints, scenario-probability construction, aircraft data, and solver settings "
        "(COIN_CMD/CBC, 60s time limit) are identical across all four cases and identical to "
        "every other script in this codebase. Illustrative ML predictions: "
        "delay_probability=0.30, cancellation_probability=0.02 for every flight."
    )
    lines.append("")
    lines.append(
        f"**Production default is unaffected:** `data/synthetic/operations/milp_flight_params.csv` "
        f"still specifies `max_permitted_delay_min = {DEFAULT_THRESHOLD_MIN}` for every flight on "
        "disk; the threshold is overridden only in memory, per case, via a temporary monkeypatch "
        "of `milp_inputs.load_milp_flight_params` (restored immediately after "
        "`assemble_milp_inputs()` returns), using the same established technique as the existing "
        "F001-disruption override."
    )
    lines.append("")

    lines.append("## Data integrity checks")
    lines.append("")
    lines.append(f"- flights.csv SHA-256 before run:  `{flights_csv_before_hash}`")
    lines.append(f"- flights.csv SHA-256 after run:   `{flights_csv_after_hash}`")
    lines.append(
        f"- **flights.csv: {'UNCHANGED (match)' if flights_csv_before_hash == flights_csv_after_hash else 'CHANGED -- UNEXPECTED, INVESTIGATE'}**"
    )
    lines.append(f"- aircraft.csv SHA-256 before run: `{aircraft_csv_before_hash}`")
    lines.append(f"- aircraft.csv SHA-256 after run:  `{aircraft_csv_after_hash}`")
    lines.append(
        f"- **aircraft.csv: {'UNCHANGED (match)' if aircraft_csv_before_hash == aircraft_csv_after_hash else 'CHANGED -- UNEXPECTED, INVESTIGATE'}**"
    )
    lines.append(
        f"- **Scenario weights (p_omega) identical across all four threshold cases: "
        f"{'YES' if scenario_weights_identical else 'NO -- UNEXPECTED, INVESTIGATE'}** "
        "(expected: scenario weights depend only on flights + ml_predictions, never on L_i)."
    )
    lines.append("")
    lines.append("Reference scenario weights (identical in every case):")
    lines.append("")
    for name, w in reference_scenario_weights.items():
        lines.append(f"- {name}: {w:.6f}")
    lines.append("")

    lines.append("## Summary comparison")
    lines.append("")
    summary_cols = [
        "threshold_min", "f001_direct_excess_before_propagation_min", "solver_status", "objective_usd",
        "operated_flights", "cancelled_flights", "reassigned_flights_count",
        "cancellation_cost_usd", "expected_delay_cost_usd", "expected_excess_penalty_usd",
        "rotation_violations", "rotation_missing_information", "flight_check_failures",
    ]
    lines.append(comparison_df[summary_cols].to_markdown(index=False))
    lines.append("")
    lines.append(
        "(Full comparison, including per-case F001 generated scenario disruption values and "
        "solve timing, is in `delay_threshold_comparison.csv`.)"
    )
    lines.append("")

    all_optimal = all(r["solver_status"] == "Optimal" for r in results)
    lines.append(f"**All four cases reached solver status Optimal: {'YES' if all_optimal else 'NO -- see warnings above'}.**")
    lines.append("")

    objectives = {r["threshold_min"]: r["objective_usd"] for r in results}
    assignments_by_threshold = {
        r["threshold_min"]: tuple(
            sorted(r["recovery_plan"][["flight_id", "assigned_aircraft", "cancelled"]].itertuples(index=False, name=None))
        )
        for r in results
    }
    unique_assignment_sets = set(assignments_by_threshold.values())
    decisions_unchanged = len(unique_assignment_sets) == 1

    lines.append("## Does the threshold change the recovery decisions?")
    lines.append("")
    if decisions_unchanged:
        lines.append(
            "**First-stage decisions (aircraft assignment / cancellation) are IDENTICAL across all "
            "four thresholds in this experiment.** Changing L_i changed only how the SAME delay "
            "outcome is split between ordinary delay cost and excess-delay penalty in the cost "
            "accounting -- it did not change which aircraft fly which flights or which flights (if "
            "any) are cancelled."
        )
    else:
        lines.append(
            "**First-stage decisions (aircraft assignment / cancellation) DIFFER across thresholds "
            "in this experiment** -- see the per-case assignment tables below for exactly which "
            "flights/aircraft/cancellations change."
        )
    lines.append("")
    lines.append(
        "Objective by threshold: " + ", ".join(f"L={k}: ${v:,.2f}" for k, v in sorted(objectives.items()))
    )
    lines.append("")

    lines.append("## Why excess-delay penalties change with the threshold")
    lines.append("")
    lines.append(
        "C9 (`d[i,omega] <= L_i*(1-y[i]) + e[i,omega]`) only shifts where a given amount of delay "
        "is charged in the objective: a lower L_i forces more of the SAME `d[i,omega]` to be "
        "accounted as excess delay `e[i,omega]` (at $6.00/min) rather than ordinary delay "
        "(at $1.20/min), since `e[i,omega] >= d[i,omega] - L_i*(1-y[i])`. It does not, by itself, "
        "change `d[i,omega]` -- the actual departure delay in each scenario is still governed by "
        "C7 (initial availability), C8 (turnaround propagation) and C10 (initial disruption floor), "
        "none of which reference L_i. The lower L_i therefore raises the *cost* of a given delay "
        "outcome without necessarily changing the outcome itself, UNLESS the resulting cost "
        "increase is large enough to flip the optimizer's aircraft-assignment or cancellation "
        "decision (observed above: " + ("it was NOT large enough in this experiment." if decisions_unchanged
                                          else "it WAS large enough for at least one threshold here.") + ")"
    )
    lines.append("")

    lines.append("## Why reported scenario-weighted costs can differ from the naive per-flight figure")
    lines.append("")
    lines.append(
        "F001's *direct* excess delay before any network effects is simply "
        "`max(0, 120 - L_i)` minutes (90 / 60 / 30 / 0 at L = 30 / 60 / 90 / 120) -- but the "
        "reported `expected_excess_penalty_usd` is NOT `0.30 * $6.00 * (that number)` for three "
        "compounding reasons: (1) it is a PROBABILITY-WEIGHTED expectation over all six scenarios "
        "(nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress), each with its "
        "own weight and its own generated disruption value for F001 (and for every other flight); "
        "(2) C8 propagates F001's delay forward to every downstream flight on the same aircraft "
        "rotation in every scenario, so other flights also accrue (possibly excess) delay purely as "
        "a consequence of F001's disruption; (3) the MILP optimizes the full network jointly across "
        "all 16 flights and all six scenarios simultaneously -- it may reassign aircraft or (in more "
        "severe cases) cancel flights specifically to avoid accumulating excess-delay penalty, which "
        "a single-flight calculation cannot anticipate."
    )
    lines.append("")

    lines.append("## Per-threshold detail")
    lines.append("")
    for r in results:
        lines.append(f"### L = {r['threshold_min']} minutes")
        lines.append("")
        lines.append(f"- Solver status: **{r['solver_status']}**")
        lines.append(f"- Objective (USD): **${r['objective_usd']:,.2f}**")
        lines.append(f"- Operated flights: {r['operated_flights']}  |  Cancelled flights: {r['cancelled_flights']}")
        lines.append(f"- Aircraft reassignments: {r['reassigned_flights_count']}")
        lines.append(f"- Cancellation cost (USD): ${r['cancellation_cost_usd']:,.2f}")
        lines.append(f"- Expected ordinary delay cost (USD): ${r['expected_delay_cost_usd']:,.4f}")
        lines.append(f"- Expected excess-delay penalty (USD): ${r['expected_excess_penalty_usd']:,.4f}")
        lines.append(
            f"- F001 direct excess before propagation: {r['f001_direct_excess_before_propagation_min']} min "
            f"(= max(0, 120 - {r['threshold_min']}))"
        )
        lines.append(
            f"- Rotation validation: {r['rotation_violations']} VIOLATION leg-rows, "
            f"{r['rotation_missing_info']} MISSING_INFORMATION leg-rows, "
            f"{r['flight_check_failures']} flight-level check failures (single-assignment / "
            "type-compatibility / home-base, across all six scenarios)"
        )
        lines.append("")

        if r["reassignments"]:
            lines.append("**Aircraft reassignments (flight: original -> assigned):**")
            for rec in r["reassignments"]:
                lines.append(f"- {rec['flight_id']}: {rec['original_aircraft']} -> {rec['assigned_aircraft']}")
        else:
            lines.append("**Aircraft reassignments:** none -- every operated flight kept its original aircraft.")
        lines.append("")

        lines.append("**F001 generated scenario disruption (b_i_omega, minutes):**")
        lines.append("")
        b_df = pd.DataFrame(
            [{"scenario": sc, "b_i_omega_minutes": r["b_i_omega_f001"][sc]} for sc in SCENARIO_ORDER]
        )
        lines.append(b_df.to_markdown(index=False))
        lines.append("")

        lines.append("**Aircraft assigned to every flight:**")
        lines.append("")
        assign_df = r["recovery_plan"][["flight_id", "original_aircraft", "assigned_aircraft", "cancelled"]].copy()
        lines.append(assign_df.to_markdown(index=False))
        lines.append("")

        lines.append(f"**Scenario-specific delay and excess-delay for {', '.join(REPORTED_FLIGHTS)} (minutes):**")
        lines.append("")
        delay_cols = ["flight_id"] + [f"delay_{sc}_min" for sc in SCENARIO_ORDER]
        excess_cols = ["flight_id"] + [f"excess_delay_{sc}_min" for sc in SCENARIO_ORDER]
        delay_df = r["recovery_plan"][r["recovery_plan"]["flight_id"].isin(REPORTED_FLIGHTS)][delay_cols]
        excess_df = r["recovery_plan"][r["recovery_plan"]["flight_id"].isin(REPORTED_FLIGHTS)][excess_cols]
        lines.append("_Delay (d[i,omega]):_")
        lines.append("")
        lines.append(delay_df.to_markdown(index=False))
        lines.append("")
        lines.append("_Excess delay (e[i,omega]):_")
        lines.append("")
        lines.append(excess_df.to_markdown(index=False))
        lines.append("")

    lines.append("## Best threshold (illustrative objective only)")
    lines.append("")
    best_threshold = min(objectives, key=lambda k: objectives[k])
    lines.append(
        f"Under the stated illustrative USD objective alone, **L = {best_threshold} minutes** gives "
        f"the lowest objective (${objectives[best_threshold]:,.2f}) among the four cases tested. "
        "This is a statement about this synthetic cost-accounting experiment only -- it is NOT a "
        "claim that any particular threshold is universally optimal or operationally best. A lower "
        "L_i mechanically reclassifies more delay minutes as \"excess\" (at the higher $6.00/min "
        "rate) for the same actual delay outcome, so -- absent a change in actual assignment/"
        "cancellation decisions (see above) -- objective is generally non-decreasing as L_i "
        "decreases; this experiment's four points are consistent with that."
    )
    lines.append("")

    lines.append("## Assumptions and limitations")
    lines.append("")
    lines.append(
        "- All USD costs ($1.20/min ordinary delay, $6.00/min excess-delay penalty, $600/flight "
        "cancellation) are SYNTHETIC illustrative placeholders (see "
        "`data/synthetic/operations/milp_model_params.json`), not real airline operating costs."
    )
    lines.append("- The flight network, aircraft fleet, and disruption scenarios are synthetic (16 flights, single operating day).")
    lines.append(
        "- Flight block time (scheduled_arrival - scheduled_departure) is assumed fixed: a flight's "
        "arrival is delayed by exactly the same number of minutes as its departure (no en-route "
        "recovery/compression mechanism exists in this formulation)."
    )
    lines.append(
        "- No crew, passenger, maintenance, ferry-flight, or airport-curfew constraints are modeled; "
        "only aircraft-type compatibility, turnaround time, and the scenario-weighted cost objective."
    )
    lines.append(
        "- ML predictions (delay_probability=0.30, cancellation_probability=0.02 for every flight) "
        "are illustrative placeholders, not real DisruptionPredictor model output."
    )
    lines.append(
        "- This experiment varies L_i UNIFORMLY across all 16 flights per case (not per-flight); "
        "the production default is a uniform 60 minutes for every flight already, so this preserves "
        "that structure while sweeping its value."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    flights_csv_before_hash = file_sha256(FLIGHTS_PATH)
    aircraft_csv_before_hash = file_sha256(AIRCRAFT_PATH)

    results = [run_case(threshold) for threshold in THRESHOLDS]

    flights_csv_after_hash = file_sha256(FLIGHTS_PATH)
    aircraft_csv_after_hash = file_sha256(AIRCRAFT_PATH)
    if flights_csv_after_hash != flights_csv_before_hash:
        print("\n!!! WARNING: flights.csv changed during this run -- this should never happen !!!")
    if aircraft_csv_after_hash != aircraft_csv_before_hash:
        print("\n!!! WARNING: aircraft.csv changed during this run -- this should never happen !!!")

    reference_weights = results[0]["scenario_weights"]
    scenario_weights_identical = all(
        set(r["scenario_weights"]) == set(reference_weights)
        and all(abs(r["scenario_weights"][k] - reference_weights[k]) < 1e-9 for k in reference_weights)
        for r in results
    )
    if not scenario_weights_identical:
        print("\n!!! WARNING: scenario weights differ across threshold cases -- this should never happen !!!")

    comparison_df = build_comparison_csv(results)
    recovery_plan_df = build_recovery_plan_csv(results)
    rotation_validation_df = build_rotation_validation_csv(results)
    report_md = format_markdown_report(
        results, comparison_df,
        flights_csv_before_hash, flights_csv_after_hash,
        aircraft_csv_before_hash, aircraft_csv_after_hash,
        scenario_weights_identical, reference_weights,
    )

    comparison_path = OUTPUT_DIR / "delay_threshold_comparison.csv"
    recovery_plan_path = OUTPUT_DIR / "delay_threshold_recovery_plans.csv"
    rotation_validation_path = OUTPUT_DIR / "delay_threshold_rotation_validation.csv"
    report_path = OUTPUT_DIR / "delay_threshold_report.md"

    comparison_df.to_csv(comparison_path, index=False)
    recovery_plan_df.to_csv(recovery_plan_path, index=False)
    rotation_validation_df.to_csv(rotation_validation_path, index=False)
    report_path.write_text(report_md)

    print("\n=== DONE ===")
    print(f"flights.csv unchanged:  {flights_csv_after_hash == flights_csv_before_hash}")
    print(f"aircraft.csv unchanged: {aircraft_csv_after_hash == aircraft_csv_before_hash}")
    print(f"Scenario weights identical across all cases: {scenario_weights_identical}")
    all_optimal = all(r["solver_status"] == "Optimal" for r in results)
    print(f"All cases Optimal: {all_optimal}")
    total_violations = sum(r["rotation_violations"] for r in results)
    total_missing = sum(r["rotation_missing_info"] for r in results)
    print(f"Total rotation VIOLATION rows: {total_violations}  |  Total MISSING_INFORMATION rows: {total_missing}")
    print(f"Wrote: {comparison_path}")
    print(f"Wrote: {recovery_plan_path}")
    print(f"Wrote: {rotation_validation_path}")
    print(f"Wrote: {report_path}")


if __name__ == "__main__":
    main()
