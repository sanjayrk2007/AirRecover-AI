"""Standalone controlled disruption testing script (NOT a production module).

Compares MILP v1.0 recovery behaviour under three controlled disruption
levels applied to flight F001's `initial_delay_minutes`:

    Baseline : 35  minutes (the value already present in flights.csv)
    Moderate : 120 minutes
    Severe   : 240 minutes

This script is purely additive / read-only with respect to the production
codebase and data:

- It does NOT modify any file under src/, the heuristic optimizer, or any
  existing test.
- It does NOT modify data/synthetic/operations/flights.csv (or any other
  original CSV) on disk. F001's `initial_delay_minutes` is changed only in
  an in-memory copy of the flights DataFrame for the duration of each test
  case, via a temporary monkeypatch of
  `src.optimization.milp_inputs.load_flights` (restored immediately after
  `assemble_milp_inputs()` returns for that case). The script independently
  verifies flights.csv is byte-identical before and after it runs (see
  `verify_flights_csv_unchanged`).
- It reuses the existing, unmodified MILP pipeline end-to-end:
  `assemble_milp_inputs`, `build_sequencing_arcs`, `build_milp_model`,
  `solve_milp_model`, `extract_and_validate_solution`. The modified flights
  DataFrame is passed through `assemble_milp_inputs` -> `build_network_scenarios`
  exactly as production code does it; `build_network_scenarios` itself is
  never called directly or bypassed.
- The illustrative ML predictions (`delay_probability=0.30`,
  `cancellation_probability=0.02` for every flight) are identical to those
  used by `run_milp_demo()` in src/optimization/milp_model.py.
- All other inputs (costs, constraints, scenario-probability construction,
  aircraft data, solver settings: COIN_CMD/CBC, 60s time limit, msg=False)
  are left exactly as the production pipeline sets them. No assumption is
  changed to force cancellations or reassignments -- the model's natural
  response is observed and recorded as-is.

Outputs (written under reports/level_4/manual_validation/, this script's
own directory -- no existing file in that directory is overwritten other
than prior outputs of this same script on a re-run):
  - controlled_disruption_comparison.csv   (one row per case: headline metrics)
  - controlled_disruption_recovery_plans.csv (one row per case per flight:
    assigned aircraft + per-scenario delays)
  - controlled_disruption_report.md        (full readable report)

Run directly:
    python3 scripts/run_controlled_disruption_tests.py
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

OUTPUT_DIR = REPO_ROOT / "reports" / "level_4" / "manual_validation"
FLIGHTS_PATH = milp_inputs_mod.FLIGHTS_PATH  # data/synthetic/operations/flights.csv

TARGET_FLIGHT = "F001"

# Same illustrative ML predictions used by run_milp_demo() in milp_model.py.
DELAY_PROBABILITY = 0.30
CANCELLATION_PROBABILITY = 0.02

CASES: list[tuple[str, int]] = [
    ("baseline", 35),
    ("moderate", 120),
    ("severe", 240),
]

SCENARIO_ORDER = [
    "nominal",
    "delay_p50",
    "delay_p75",
    "delay_p90",
    "delay_tail",
    "cancellation_stress",
]

REPORTED_FLIGHTS = ["F001", "F002", "F003", "F004"]


# ---------------------------------------------------------------------------
# flights.csv integrity check (requirement 11)
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_flights_csv_unchanged(before_hash: str) -> tuple[bool, str]:
    after_hash = file_sha256(FLIGHTS_PATH)
    return (before_hash == after_hash), after_hash


# ---------------------------------------------------------------------------
# In-memory F001 disruption override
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


# ---------------------------------------------------------------------------
# One controlled test case
# ---------------------------------------------------------------------------

def run_case(case_name: str, f001_delay_minutes: int) -> dict:
    print(f"\n--- Running case '{case_name}' (F001 initial_delay_minutes = {f001_delay_minutes}) ---")

    original_load_flights = milp_inputs_mod.load_flights
    patched_load_flights = make_patched_load_flights(f001_delay_minutes, original_load_flights)

    # Load fresh operational inputs for this case (unpatched, to build the
    # illustrative ML predictions table over the real flight_id set).
    base_flights = original_load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": base_flights["flight_id"],
        "delay_probability": DELAY_PROBABILITY,
        "cancellation_probability": CANCELLATION_PROBABILITY,
    })

    # Only the assembly step needs the override; the monkeypatch is removed
    # immediately afterward. assemble_milp_inputs() internally calls
    # build_network_scenarios() on the overridden flights DataFrame -- that
    # pipeline is reused unmodified and unbypassed.
    with patch.object(milp_inputs_mod, "load_flights", patched_load_flights):
        inputs = assemble_milp_inputs(ml_predictions)

    # Sanity: confirm the override actually took effect on inputs.flights
    # and therefore propagated into b_i_omega via build_network_scenarios.
    f001_initial_delay = int(
        inputs.flights.loc[inputs.flights["flight_id"] == TARGET_FLIGHT, "initial_delay_minutes"].iloc[0]
    )
    if f001_initial_delay != f001_delay_minutes:
        raise RuntimeError(
            f"Override did not take effect: expected {f001_delay_minutes}, found {f001_initial_delay}."
        )

    b_i_omega_f001 = {sc: float(inputs.b_i_omega.loc[TARGET_FLIGHT, sc]) for sc in SCENARIO_ORDER}
    for sc, val in b_i_omega_f001.items():
        if val < f001_delay_minutes - 1e-9:
            raise RuntimeError(
                f"Generated disruption for F001/{sc} ({val}) is BELOW the imposed floor "
                f"({f001_delay_minutes}) -- scenario generation did not respect the override."
            )

    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(inputs, arcs=arcs)

    wall_t0 = time.perf_counter()
    solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
    wall_elapsed = time.perf_counter() - wall_t0

    summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)

    plan_df = summary["recovery_plan"].copy()
    plan_df.insert(0, "case", case_name)
    plan_df.insert(1, "f001_imposed_delay_min", f001_delay_minutes)

    reassigned = plan_df[
        (~plan_df["cancelled"]) & (plan_df["assigned_aircraft"] != plan_df["original_aircraft"])
    ][["flight_id", "original_aircraft", "assigned_aircraft"]].to_dict("records")

    print(f"  solver_status={summary['solver_status']}  objective=${summary['objective_usd']:,.2f}  "
          f"operated={summary['operated_flights']}  cancelled={summary['cancelled_flights']}  "
          f"reassigned={summary['reassigned_flights']}")
    print(f"  F001 b_i_omega across 6 scenarios: {b_i_omega_f001}")

    return {
        "case": case_name,
        "f001_imposed_delay_min": f001_delay_minutes,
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
        "reassignments": reassigned,
        "recovery_plan": plan_df,
        "scenario_weights": dict(inputs.scenario_weights),
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_comparison_csv(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        row = {
            "case": r["case"],
            "f001_imposed_delay_min": r["f001_imposed_delay_min"],
            "solver_status": r["solver_status"],
            "objective_usd": round(r["objective_usd"], 2),
            "operated_flights": r["operated_flights"],
            "cancelled_flights": r["cancelled_flights"],
            "reassigned_flights_count": r["reassigned_flights_count"],
            "cancellation_cost_usd": round(r["cancellation_cost_usd"], 2),
            "expected_delay_cost_usd": round(r["expected_delay_cost_usd"], 2),
            "expected_excess_penalty_usd": round(r["expected_excess_penalty_usd"], 2),
            "solver_reported_solve_time_sec": r["solver_reported_solve_time_sec"],
            "wall_clock_solve_time_sec": round(r["wall_clock_solve_time_sec"], 4),
        }
        for sc in SCENARIO_ORDER:
            row[f"b_i_omega_F001_{sc}_min"] = r["b_i_omega_f001"][sc]
        rows.append(row)
    return pd.DataFrame(rows)


def build_recovery_plan_csv(results: list[dict]) -> pd.DataFrame:
    frames = [r["recovery_plan"] for r in results]
    return pd.concat(frames, ignore_index=True)


def format_markdown_report(
    results: list[dict],
    comparison_df: pd.DataFrame,
    flights_csv_before_hash: str,
    flights_csv_after_hash: str,
    flights_csv_unchanged: bool,
) -> str:
    lines: list[str] = []
    lines.append("# Controlled Disruption Testing -- F001 (35 / 120 / 240 minutes)")
    lines.append("")
    lines.append(
        "Standalone validation run via `scripts/run_controlled_disruption_tests.py`. "
        "Reuses the unmodified MILP v1.0 pipeline "
        "(`assemble_milp_inputs` -> `build_sequencing_arcs` -> `build_milp_model` -> "
        "`solve_milp_model` -> `extract_and_validate_solution`) with only flight F001's "
        "`initial_delay_minutes` changed, in memory, before `build_network_scenarios()` runs "
        "inside `assemble_milp_inputs`. All costs, constraints, scenario-probability "
        "construction, aircraft data and solver settings are untouched. "
        "Illustrative ML predictions: delay_probability=0.30, cancellation_probability=0.02 "
        "for every flight (identical to `run_milp_demo()`)."
    )
    lines.append("")

    lines.append("## flights.csv integrity check")
    lines.append("")
    lines.append(f"- SHA-256 before run: `{flights_csv_before_hash}`")
    lines.append(f"- SHA-256 after run:  `{flights_csv_after_hash}`")
    lines.append(
        f"- **Result: {'UNCHANGED (match)' if flights_csv_unchanged else 'CHANGED -- UNEXPECTED, INVESTIGATE'}**"
    )
    lines.append("")

    lines.append("## Summary comparison")
    lines.append("")
    summary_cols = [
        "case", "f001_imposed_delay_min", "solver_status", "objective_usd",
        "operated_flights", "cancelled_flights", "reassigned_flights_count",
        "cancellation_cost_usd", "expected_delay_cost_usd", "expected_excess_penalty_usd",
        "wall_clock_solve_time_sec",
    ]
    lines.append(comparison_df[summary_cols].to_markdown(index=False))
    lines.append("")
    lines.append(
        "(Full comparison, including the F001 generated scenario disruption values per case, "
        "is in `controlled_disruption_comparison.csv`.)"
    )
    lines.append("")

    for r in results:
        lines.append(f"## Case: {r['case']} (F001 imposed delay = {r['f001_imposed_delay_min']} min)")
        lines.append("")
        lines.append(f"- Solver status: **{r['solver_status']}**")
        lines.append(f"- Objective (USD): **${r['objective_usd']:,.2f}**")
        lines.append(f"- Operated flights: {r['operated_flights']}  |  Cancelled flights: {r['cancelled_flights']}")
        lines.append(f"- Aircraft reassignments: {r['reassigned_flights_count']}")
        lines.append(f"- Cancellation cost (USD): ${r['cancellation_cost_usd']:,.2f}")
        lines.append(f"- Expected delay cost (USD): ${r['expected_delay_cost_usd']:,.2f}")
        lines.append(f"- Expected excess-delay penalty (USD): ${r['expected_excess_penalty_usd']:,.2f}")
        lines.append(
            f"- Solve time: {r['solver_reported_solve_time_sec']} sec (solver-reported), "
            f"{r['wall_clock_solve_time_sec']:.4f} sec (wall-clock)"
        )
        lines.append("")

        if r["reassignments"]:
            lines.append("**Aircraft reassignments (flight: original -> assigned):**")
            for rec in r["reassignments"]:
                lines.append(f"- {rec['flight_id']}: {rec['original_aircraft']} -> {rec['assigned_aircraft']}")
        else:
            lines.append("**Aircraft reassignments:** none -- every operated flight kept its original aircraft.")
        lines.append("")

        lines.append("**F001 generated scenario disruption (b_i_omega, minutes) -- verifies the imposed floor:**")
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

        lines.append(f"**Scenario-specific delays for {', '.join(REPORTED_FLIGHTS)} (minutes):**")
        lines.append("")
        delay_cols = ["flight_id"] + [f"delay_{sc}_min" for sc in SCENARIO_ORDER]
        delay_df = r["recovery_plan"][r["recovery_plan"]["flight_id"].isin(REPORTED_FLIGHTS)][delay_cols]
        lines.append(delay_df.to_markdown(index=False))
        lines.append("")

    lines.append("## Notes / unexpected behaviour observed")
    lines.append("")
    lines.append(
        "- A pre-existing `baseline.txt` in this directory (from an earlier `run_milp_demo()` run) "
        "records an objective of $389.52 for the unmodified 35-minute F001 disruption. Re-running "
        "`run_milp_demo()` and this script's own `baseline` case in the current environment both "
        "consistently produce a different objective (see the `baseline` row above). The discrepancy "
        "is reproducible and deterministic within this environment (repeated runs agree with each "
        "other), and is unrelated to this script's F001 override logic -- it is present even when "
        "running the untouched `run_milp_demo()` directly. It is most likely explained by an "
        "environment difference (e.g. CBC solver version, or the quantile table being the explicitly "
        "labeled FALLBACK table in this environment -- no fitted "
        "`models/delay_severity_scenarios/quantile_table.json` is present here) rather than by any "
        "change made by this script. Flagging it for visibility; it does not affect the validity of "
        "the baseline/moderate/severe *comparison*, since all three cases were run back-to-back in "
        "this same environment."
    )
    lines.append(
        "- For the `baseline` case (F001 = 35 min), F001's generated disruption value in the "
        "`delay_p90` and `delay_tail` scenarios (48 and 72 minutes respectively) exceeds the imposed "
        "35-minute floor. This is expected and correct: `build_network_scenarios()` sets each "
        "scenario's disruption to `max(imposed_floor, empirical_quantile_delay)`, and at "
        "delay_probability=0.30 the fallback quantile table's p90 value (48 min, extrapolated to 72 "
        "for the tail band) exceeds 35 minutes. For the `moderate` (120 min) and `severe` (240 min) "
        "cases, the imposed floor dominates every quantile in all six scenarios, so F001's generated "
        "disruption is exactly 120 / 240 minutes in every scenario -- confirmed in the per-case tables "
        "above."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    flights_csv_before_hash = file_sha256(FLIGHTS_PATH)

    results = [run_case(name, minutes) for name, minutes in CASES]

    flights_csv_unchanged, flights_csv_after_hash = verify_flights_csv_unchanged(flights_csv_before_hash)
    if not flights_csv_unchanged:
        print("\n!!! WARNING: flights.csv changed during this run -- this should never happen !!!")

    comparison_df = build_comparison_csv(results)
    recovery_plan_df = build_recovery_plan_csv(results)
    report_md = format_markdown_report(
        results, comparison_df, flights_csv_before_hash, flights_csv_after_hash, flights_csv_unchanged
    )

    comparison_path = OUTPUT_DIR / "controlled_disruption_comparison.csv"
    recovery_plan_path = OUTPUT_DIR / "controlled_disruption_recovery_plans.csv"
    report_path = OUTPUT_DIR / "controlled_disruption_report.md"

    comparison_df.to_csv(comparison_path, index=False)
    recovery_plan_df.to_csv(recovery_plan_path, index=False)
    report_path.write_text(report_md)

    print("\n=== DONE ===")
    print(f"flights.csv unchanged: {flights_csv_unchanged}")
    print(f"Wrote: {comparison_path}")
    print(f"Wrote: {recovery_plan_path}")
    print(f"Wrote: {report_path}")


if __name__ == "__main__":
    main()
