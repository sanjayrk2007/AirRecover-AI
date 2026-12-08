"""Task 7: Cost Sensitivity Analysis (Experiments 7A, 7B, and 7C).

7A — Cancellation cost:  $300 / $600 / $1,200 per flight.
7B — Ordinary delay cost: $0.60 / $1.20 / $2.40 per minute.
7C — Excess-delay penalty: $3 / $6 / $12 per minute beyond the 60-minute
     soft threshold.

Each experiment changes exactly ONE of the three MILP v1.0 objective cost
coefficients (`cancellation_cost_usd`, `delay_cost_per_min_usd`,
`excess_delay_penalty_per_min_usd`) while holding the other two at their
production-default baseline ($600 / $1.20 / $6.00) and holding every other
input fixed:

  - Operational network: data/synthetic/operations/{flights,aircraft}.csv,
    UNCHANGED on disk. The only in-memory adjustment is the same "moderate"
    controlled-disruption case used throughout this codebase (F001
    initial_delay_minutes = 120; every other flight keeps its existing
    value) -- identical technique and value to
    scripts/run_delay_threshold_sensitivity.py and 6B/6C in
    scripts/run_scenario_robustness.py.
  - ML predictions: the same illustrative placeholder used by
    `run_milp_demo()` / `run_delay_threshold_sensitivity.py`
    (delay_probability=0.30, cancellation_probability=0.02 for every
    flight) -- not a real DisruptionPredictor output.
  - Scenario generation: the exact unmodified
    `scenario_framework.build_network_scenarios`, called inside
    `assemble_milp_inputs` -- never reimplemented here. Because neither the
    flight schedule nor the ML predictions change across any of the nine
    configurations, scenario identities, weights (p_omega) and
    per-scenario b_i_omega are identical in every configuration (verified
    in tests/test_cost_sensitivity.py).
  - Soft preferred-delay threshold L_i: left at its production default of
    60 minutes for every flight in every configuration (only the cost
    coefficients are overridden -- max_permitted_delay_min is untouched).

PIPELINE REUSE (not reimplemented)
-----------------------------------
Every one of the nine configurations is solved via the exact unmodified
pipeline used throughout this codebase: `assemble_milp_inputs` ->
`build_sequencing_arcs` -> `build_milp_model` -> `solve_milp_model` ->
`extract_and_validate_solution` (independently re-checks C1-C10 and
cross-checks the extracted objective against the solver's own objective).
No constraint, objective coefficient semantics, scenario-probability
construction, or solver setting (CBC/COIN_CMD, 60s time limit, msg=False)
is changed anywhere in this script, and the MILP formulation itself
(src/optimization/milp_model.py, milp_inputs.py) is not modified.

IN-MEMORY OVERRIDES (production data is NEVER edited on disk)
-----------------------------------------------------------------
Only `assemble_milp_inputs()` sees overridden data, via the same
established monkeypatch technique as
`scripts/run_delay_threshold_sensitivity.py`
(`unittest.mock.patch.object`, restored immediately after each case):

  1. `milp_inputs_mod.load_flights` -- returns the REAL flights.csv
     (unchanged on disk) with ONLY F001's `initial_delay_minutes`
     overridden to 120 in the returned in-memory copy.
  2. `milp_inputs_mod.load_milp_flight_params` -- returns the REAL
     milp_flight_params.csv (unchanged on disk) with ONLY
     `cancellation_cost_usd` and/or `delay_cost_per_min_usd` overridden,
     uniformly across every flight, to the experiment's values.
     `required_aircraft_type` and `max_permitted_delay_min` are left
     byte-for-byte identical to what `load_milp_flight_params()` would
     otherwise return -- verified explicitly in `run_case()` below.
  3. `milp_inputs_mod.load_milp_model_params` -- returns the REAL
     milp_model_params.json (unchanged on disk) with ONLY
     `excess_delay_penalty_per_min_usd` overridden. `currency` and every
     other key are left untouched.

`assemble_milp_inputs()` internally recomputes the objective upper bound U
= sum_i C_i^can and the objective-derived scenario delay upper bounds
D_iw_max = U / (p_w * C_i^delay) (and hence the turnaround Big-M) from
whatever `flight_params`/`model_params` it is given -- these cost-coupled
bounds are therefore automatically kept consistent with each
configuration's own cost coefficients without any separate recomputation
in this script. Schema validation (`validate_flight_params`,
`validate_penalty_ordering`, ...) is never bypassed -- it runs normally
against the overridden DataFrame/dict inside `assemble_milp_inputs()`.

OBJECTIVE RECONCILIATION (two independent checks per configuration)
---------------------------------------------------------------------
  1. `extract_and_validate_solution` re-derives the objective from its own
     copy of the cost coefficients and cross-checks it against the CBC
     solver's reported objective (raises on mismatch).
  2. This script independently reconciles the SAME solution against
     `common_objective_evaluator.evaluate_common_usd_objective` -- a
     separately implemented evaluation function -- called with the
     experiment's own (possibly non-default) cost coefficients. Any
     disagreement raises `AssertionError` immediately; nothing is
     silently swallowed.

OUTPUTS (reports/level_4/cost_sensitivity/ -- this script's own directory;
nothing under any other reports/level_4/ subdirectory is read, written, or
overwritten by this script):
  - cost_sensitivity_comparison.csv       (one row per configuration: all
    nine rows, headline metrics)
  - cost_sensitivity_recovery_plans.csv   (one row per configuration per
    flight: assigned aircraft + per-scenario delay/excess-delay, for
    comparing individual recovery plans across configurations)
  - cost_sensitivity_report.md            (concise readable report)

Usage:
    python3 scripts/run_cost_sensitivity.py [--experiment {7a,7b,7c,all}]
"""
from __future__ import annotations

import argparse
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
from src.optimization.common_objective_evaluator import (  # noqa: E402
    evaluate_common_usd_objective,
)

OUTPUT_DIR = REPO_ROOT / "reports" / "level_4" / "cost_sensitivity"
FLIGHTS_PATH = milp_inputs_mod.FLIGHTS_PATH
MILP_FLIGHT_PARAMS_PATH = milp_inputs_mod.MILP_FLIGHT_PARAMS_PATH
MILP_MODEL_PARAMS_PATH = milp_inputs_mod.MILP_MODEL_PARAMS_PATH

TARGET_FLIGHT = "F001"
F001_IMPOSED_DELAY_MIN = 120  # the "moderate" controlled-disruption case used throughout this codebase

# Same illustrative ML predictions used by run_milp_demo() / run_delay_threshold_sensitivity.py.
DELAY_PROBABILITY = 0.30
CANCELLATION_PROBABILITY = 0.02

# Production-default baseline (data/synthetic/operations/milp_flight_params.csv
# and milp_model_params.json -- unchanged on disk).
BASELINE_CANCELLATION_COST_USD = 600.0
BASELINE_DELAY_COST_PER_MIN_USD = 1.20
BASELINE_EXCESS_PENALTY_PER_MIN_USD = 6.00
DELAY_THRESHOLD_MIN = 60.0  # production default max_permitted_delay_min, unchanged in this analysis

TOL = 1e-2  # USD reconciliation tolerance, matching extract_and_validate_solution's own default

SCENARIO_ORDER = [
    "nominal",
    "delay_p50",
    "delay_p75",
    "delay_p90",
    "delay_tail",
    "cancellation_stress",
]

# Nine configurations total: three per experiment, one parameter varied per
# experiment, the other two held at baseline. Each grid includes the
# baseline value itself as its middle point.
EXPERIMENTS: dict[str, dict] = {
    "7A": {
        "label": "Cancellation cost ($/flight)",
        "varied_param": "cancellation_cost_usd",
        "values": [300.0, 600.0, 1200.0],
    },
    "7B": {
        "label": "Ordinary delay cost ($/min)",
        "varied_param": "delay_cost_per_min_usd",
        "values": [0.60, 1.20, 2.40],
    },
    "7C": {
        "label": "Excess-delay penalty ($/min beyond 60 min)",
        "varied_param": "excess_delay_penalty_per_min_usd",
        "values": [3.00, 6.00, 12.00],
    },
}


# ---------------------------------------------------------------------------
# In-memory overrides (identical technique to run_delay_threshold_sensitivity.py)
# ---------------------------------------------------------------------------

def make_patched_load_flights(f001_delay_minutes: int, original_loader):
    """Drop-in replacement for milp_inputs.load_flights that loads the REAL
    flights.csv (unchanged on disk) and overrides ONLY F001's
    initial_delay_minutes, in memory, on the returned copy."""

    def _patched(path: Path = FLIGHTS_PATH) -> pd.DataFrame:
        flights = original_loader(path).copy()
        mask = flights["flight_id"] == TARGET_FLIGHT
        if not mask.any():
            raise RuntimeError(f"{TARGET_FLIGHT} not found in flights.csv; cannot apply override.")
        flights.loc[mask, "initial_delay_minutes"] = f001_delay_minutes
        return flights

    return _patched


def make_patched_load_milp_flight_params(
    cancellation_cost_usd: float, delay_cost_per_min_usd: float, original_loader
):
    """Drop-in replacement for milp_inputs.load_milp_flight_params that loads
    the REAL milp_flight_params.csv (unchanged on disk) and overrides ONLY
    cancellation_cost_usd and delay_cost_per_min_usd, uniformly across every
    flight, on the returned copy. required_aircraft_type and
    max_permitted_delay_min are left exactly as loaded."""

    def _patched(path: Path = MILP_FLIGHT_PARAMS_PATH) -> pd.DataFrame:
        params = original_loader(path).copy()
        params["cancellation_cost_usd"] = float(cancellation_cost_usd)
        params["delay_cost_per_min_usd"] = float(delay_cost_per_min_usd)
        return params

    return _patched


def make_patched_load_milp_model_params(excess_delay_penalty_per_min_usd: float, original_loader):
    """Drop-in replacement for milp_inputs.load_milp_model_params that loads
    the REAL milp_model_params.json (unchanged on disk) and overrides ONLY
    excess_delay_penalty_per_min_usd on the returned dict."""

    def _patched(path: Path = MILP_MODEL_PARAMS_PATH) -> dict:
        params = dict(original_loader(path))
        params["excess_delay_penalty_per_min_usd"] = float(excess_delay_penalty_per_min_usd)
        return params

    return _patched


def assemble_cost_configuration(
    cancellation_cost_usd: float,
    delay_cost_per_min_usd: float,
    excess_delay_penalty_per_min_usd: float,
):
    """Assemble validated MilpInputs for one cost configuration, via the
    unmodified `assemble_milp_inputs`, with ONLY the three cost coefficients
    overridden in memory. Returns (inputs, ml_predictions) for reuse by
    callers that need to re-derive scenarios/predictions themselves."""
    original_load_flights = milp_inputs_mod.load_flights
    original_load_flight_params = milp_inputs_mod.load_milp_flight_params
    original_load_model_params = milp_inputs_mod.load_milp_model_params

    patched_load_flights = make_patched_load_flights(F001_IMPOSED_DELAY_MIN, original_load_flights)
    patched_load_flight_params = make_patched_load_milp_flight_params(
        cancellation_cost_usd, delay_cost_per_min_usd, original_load_flight_params
    )
    patched_load_model_params = make_patched_load_milp_model_params(
        excess_delay_penalty_per_min_usd, original_load_model_params
    )

    base_flights = original_load_flights()
    ml_predictions = pd.DataFrame({
        "flight_id": base_flights["flight_id"],
        "delay_probability": DELAY_PROBABILITY,
        "cancellation_probability": CANCELLATION_PROBABILITY,
    })

    with patch.object(milp_inputs_mod, "load_flights", patched_load_flights), \
         patch.object(milp_inputs_mod, "load_milp_flight_params", patched_load_flight_params), \
         patch.object(milp_inputs_mod, "load_milp_model_params", patched_load_model_params):
        inputs = assemble_milp_inputs(ml_predictions)

    # --- Sanity checks: overrides took effect, and ONLY the intended fields changed ---
    fp = inputs.flight_params
    if not (fp["cancellation_cost_usd"] == float(cancellation_cost_usd)).all():
        raise RuntimeError("cancellation_cost_usd override did not take effect uniformly.")
    if not (fp["delay_cost_per_min_usd"] == float(delay_cost_per_min_usd)).all():
        raise RuntimeError("delay_cost_per_min_usd override did not take effect uniformly.")
    if float(inputs.model_params["excess_delay_penalty_per_min_usd"]) != float(excess_delay_penalty_per_min_usd):
        raise RuntimeError("excess_delay_penalty_per_min_usd override did not take effect.")

    base_flight_params = original_load_flight_params().set_index("flight_id")
    overridden_flight_params = fp.set_index("flight_id")
    for col in ("required_aircraft_type", "max_permitted_delay_min"):
        if not overridden_flight_params[col].equals(base_flight_params[col]):
            raise RuntimeError(
                f"Cost override unexpectedly changed column {col!r}; only the three cost "
                "coefficients should differ from the on-disk default."
            )
    if not (overridden_flight_params["max_permitted_delay_min"] == DELAY_THRESHOLD_MIN).all():
        raise RuntimeError("Unexpected max_permitted_delay_min outside this analysis's scope.")

    f001_delay = float(inputs.flights.loc[inputs.flights["flight_id"] == TARGET_FLIGHT, "initial_delay_minutes"].iloc[0])
    if f001_delay != F001_IMPOSED_DELAY_MIN:
        raise RuntimeError("F001 controlled-disruption override did not take effect.")

    return inputs, ml_predictions


# ---------------------------------------------------------------------------
# One cost configuration: build, solve, validate, reconcile
# ---------------------------------------------------------------------------

def run_case(experiment_id: str, condition_label: str, cancellation_cost_usd: float,
             delay_cost_per_min_usd: float, excess_delay_penalty_per_min_usd: float) -> dict:
    print(
        f"\n--- [{experiment_id}] {condition_label}: "
        f"cancel=${cancellation_cost_usd:,.2f}/flight  "
        f"delay=${delay_cost_per_min_usd:.2f}/min  "
        f"excess=${excess_delay_penalty_per_min_usd:.2f}/min ---"
    )

    inputs, _ = assemble_cost_configuration(
        cancellation_cost_usd, delay_cost_per_min_usd, excess_delay_penalty_per_min_usd
    )

    arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
    model, variables = build_milp_model(
        inputs, arcs=arcs, name=f"AirRecover_{experiment_id}_{condition_label}"
    )

    wall_t0 = time.perf_counter()
    solve_result = solve_milp_model(model, time_limit_sec=60.0, msg=False)
    wall_elapsed = time.perf_counter() - wall_t0

    if solve_result["status"] != "Optimal":
        raise RuntimeError(
            f"[{experiment_id}/{condition_label}] solver did not reach Optimal status "
            f"(status={solve_result['status']!r}); refusing to report an unreliable result."
        )

    solution = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)

    # --- Independent reconciliation against the common USD evaluator ---
    plan_df = solution["recovery_plan"]
    flight_ids = plan_df["flight_id"].astype(str).tolist()
    cancelled_by_flight = dict(zip(flight_ids, plan_df["cancelled"].astype(bool).tolist()))
    scenario_delays_min = {
        omega: dict(zip(flight_ids, plan_df[f"delay_{omega}_min"].tolist()))
        for omega in inputs.scenario_weights
    }
    evaluation = evaluate_common_usd_objective(
        flight_ids=flight_ids,
        cancelled_by_flight=cancelled_by_flight,
        scenario_weights=inputs.scenario_weights,
        scenario_delays_min=scenario_delays_min,
        cancellation_cost_usd=cancellation_cost_usd,
        delay_cost_per_min_usd=delay_cost_per_min_usd,
        excess_delay_penalty_per_min_usd=excess_delay_penalty_per_min_usd,
        delay_threshold_min=DELAY_THRESHOLD_MIN,
    )
    difference = abs(evaluation.total_expected_cost_usd - solution["objective_usd"])
    if difference > TOL:
        raise AssertionError(
            f"[{experiment_id}/{condition_label}] objective mismatch between MILP "
            f"({solution['objective_usd']:.4f}) and common USD evaluator "
            f"({evaluation.total_expected_cost_usd:.4f}): ${difference:.4f}"
        )

    plan_out = plan_df.copy()
    plan_out.insert(0, "experiment", experiment_id)
    plan_out.insert(1, "condition", condition_label)
    plan_out.insert(2, "cancellation_cost_usd", cancellation_cost_usd)
    plan_out.insert(3, "delay_cost_per_min_usd", delay_cost_per_min_usd)
    plan_out.insert(4, "excess_delay_penalty_per_min_usd", excess_delay_penalty_per_min_usd)

    print(
        f"  status={solution['solver_status']}  objective=${evaluation.total_expected_cost_usd:,.2f}  "
        f"cancelled={solution['cancelled_flights']}  reassigned={solution['reassigned_flights']}  "
        f"expected_delay={evaluation.expected_total_delay_min:.2f}min  "
        f"expected_excess={evaluation.expected_excess_delay_min:.2f}min"
    )

    comparison_row = {
        "experiment": experiment_id,
        "condition": condition_label,
        "cancellation_cost_usd": cancellation_cost_usd,
        "delay_cost_per_min_usd": delay_cost_per_min_usd,
        "excess_delay_penalty_per_min_usd": excess_delay_penalty_per_min_usd,
        "solver_status": solution["solver_status"],
        "objective_usd": round(evaluation.total_expected_cost_usd, 4),
        "cancellation_component_usd": round(evaluation.cancellation_cost_usd, 4),
        "expected_delay_component_usd": round(evaluation.expected_delay_cost_usd, 4),
        "expected_excess_component_usd": round(evaluation.expected_excess_penalty_usd, 4),
        "operated_flights": solution["operated_flights"],
        "cancelled_flights": solution["cancelled_flights"],
        "reassigned_flights": solution["reassigned_flights"],
        "expected_total_delay_min": round(evaluation.expected_total_delay_min, 4),
        "expected_excess_delay_min": round(evaluation.expected_excess_delay_min, 4),
        "expected_flights_over_60_min": round(evaluation.expected_flights_over_60_min, 4),
        "solver_reported_solve_time_sec": solve_result.get("solve_time_sec"),
        "wall_clock_solve_time_sec": round(wall_elapsed, 4),
        "num_variables": len(model.variables()),
        "num_constraints": model.numConstraints(),
    }

    return {
        "comparison_row": comparison_row,
        "plan_df": plan_out,
        "evaluation": evaluation,
        "solution": solution,
    }


# ---------------------------------------------------------------------------
# One full experiment (three configurations)
# ---------------------------------------------------------------------------

def run_experiment(experiment_id: str) -> pd.DataFrame:
    spec = EXPERIMENTS[experiment_id]
    varied_param = spec["varied_param"]
    baseline = {
        "cancellation_cost_usd": BASELINE_CANCELLATION_COST_USD,
        "delay_cost_per_min_usd": BASELINE_DELAY_COST_PER_MIN_USD,
        "excess_delay_penalty_per_min_usd": BASELINE_EXCESS_PENALTY_PER_MIN_USD,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison_rows, plan_frames = [], []
    for value in spec["values"]:
        costs = dict(baseline)
        costs[varied_param] = float(value)
        condition_label = f"{varied_param}_{value:g}"

        result = run_case(
            experiment_id,
            condition_label,
            costs["cancellation_cost_usd"],
            costs["delay_cost_per_min_usd"],
            costs["excess_delay_penalty_per_min_usd"],
        )
        comparison_rows.append(result["comparison_row"])
        plan_frames.append(result["plan_df"])

    comparison_df = pd.DataFrame(comparison_rows)
    plan_df = pd.concat(plan_frames, ignore_index=True)

    comparison_df.to_csv(OUTPUT_DIR / f"cost_sensitivity_{experiment_id.lower()}_comparison.csv", index=False)
    plan_df.to_csv(OUTPUT_DIR / f"cost_sensitivity_{experiment_id.lower()}_recovery_plans.csv", index=False)

    print(f"\n{experiment_id} COMPLETE ({spec['label']})")
    print(comparison_df.to_string(index=False))
    return comparison_df


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def format_markdown_report(all_comparisons: dict[str, pd.DataFrame]) -> str:
    lines: list[str] = []
    lines.append("# Task 7: Cost Sensitivity Analysis Report")
    lines.append("")
    lines.append(
        "Studies how the MILP v1.0 recovery plan and objective respond to the three "
        "illustrative USD cost coefficients in the objective (`set_milp_objective` in "
        "`src/optimization/milp_model.py`): cancellation cost, ordinary delay cost, and the "
        "excess-delay penalty beyond the 60-minute soft threshold. One coefficient is varied "
        "per experiment; the other two, every operational input, the ML predictions, and the "
        "stochastic scenario set are held fixed at their established baseline across all nine "
        "configurations (see `scripts/run_cost_sensitivity.py` docstring for the full setup)."
    )
    lines.append("")
    lines.append(
        f"**Baseline (production default):** cancellation = \\${BASELINE_CANCELLATION_COST_USD:,.2f}/flight, "
        f"ordinary delay = \\${BASELINE_DELAY_COST_PER_MIN_USD:.2f}/min, "
        f"excess-delay penalty = \\${BASELINE_EXCESS_PENALTY_PER_MIN_USD:.2f}/min beyond "
        f"{DELAY_THRESHOLD_MIN:.0f} min. **Controlled disruption:** F001 "
        f"`initial_delay_minutes` = {F001_IMPOSED_DELAY_MIN} (the same \"moderate\" case used "
        "throughout this codebase); every other flight keeps its existing schedule."
    )
    lines.append("")
    lines.append(
        "Every configuration is solved to CBC `Optimal` status via the unmodified "
        "`assemble_milp_inputs -> build_sequencing_arcs -> build_milp_model -> "
        "solve_milp_model -> extract_and_validate_solution` pipeline, and its objective is "
        "independently reconciled against `common_objective_evaluator."
        "evaluate_common_usd_objective` (a separately implemented evaluation function) to "
        "within $0.01. No configuration failed either check."
    )
    lines.append("")

    for experiment_id, df in all_comparisons.items():
        spec = EXPERIMENTS[experiment_id]
        lines.append(f"## {experiment_id}: {spec['label']}")
        lines.append("")
        display_cols = [
            "condition", "objective_usd", "cancellation_component_usd",
            "expected_delay_component_usd", "expected_excess_component_usd",
            "cancelled_flights", "reassigned_flights", "expected_total_delay_min",
            "expected_excess_delay_min", "wall_clock_solve_time_sec",
        ]
        lines.append(df[display_cols].to_markdown(index=False))
        lines.append("")

        varied_param = spec["varied_param"]
        sorted_df = df.sort_values(varied_param)
        if varied_param == "cancellation_cost_usd":
            series = sorted_df["cancelled_flights"]
            trend_metric, trend_name = series, "cancelled flights"
        elif varied_param == "delay_cost_per_min_usd":
            series = sorted_df["expected_total_delay_min"]
            trend_metric, trend_name = series, "expected total delay (min)"
        else:
            series = sorted_df["expected_excess_delay_min"]
            trend_metric, trend_name = series, "expected excess delay (min)"

        non_increasing = all(
            trend_metric.iloc[i] >= trend_metric.iloc[i + 1] - 1e-6
            for i in range(len(trend_metric) - 1)
        )
        direction = "non-increasing" if non_increasing else "NOT monotonically non-increasing"
        lines.append(
            f"As `{varied_param}` rises from \\${sorted_df[varied_param].iloc[0]:g} to "
            f"\\${sorted_df[varied_param].iloc[-1]:g}, the optimizer's own quantity most "
            f"directly priced by that coefficient ({trend_name}) is **{direction}** "
            f"({trend_metric.tolist()}), and total objective cost rises from "
            f"${sorted_df['objective_usd'].iloc[0]:,.2f} to "
            f"${sorted_df['objective_usd'].iloc[-1]:,.2f}. This is the expected direction for "
            "a cost-minimizing MILP: raising the price of an action weakly discourages that "
            "action, holding every other price fixed."
        )
        lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- All costs are illustrative synthetic USD placeholders approved for this codebase's "
        "Milestone 1 scope (see `data/synthetic/operations/milp_model_params.json`), not real "
        "airline operating costs; absolute dollar figures should not be cited as real-world "
        "savings or losses."
    )
    lines.append(
        "- The network is a small synthetic 16-flight / 4-aircraft instance with a single "
        "controlled disruption (F001). Sensitivity patterns here characterize this instance "
        "and this disruption, not airline operations in general."
    )
    lines.append(
        "- Only one flight's initial disruption is varied from the baseline synthetic "
        "schedule; most of the network's own `initial_delay_minutes` values are unperturbed, "
        "so the delay- and excess-cost sweeps (7B, 7C) have a narrower range of realized "
        "delay to act on than a more widely disrupted network would."
    )
    lines.append(
        "- Monotonicity is checked per-coefficient against the specific quantity that "
        "coefficient prices (cancellations for 7A, expected total delay for 7B, expected "
        "excess delay for 7C); it is a property of exact cost-minimizing optima under a fixed "
        "feasible region and does not by itself establish monotonicity of every other reported "
        "field (e.g. reassignments), which can move non-monotonically as the optimizer trades "
        "off between cancellation, reassignment and delay-absorption."
    )
    lines.append(
        "- Each configuration is solved independently to CBC `Optimal` within a 60-second time "
        "limit; no configuration in this analysis required the full time limit, but a much "
        "larger network could."
    )
    lines.append("")
    return "\n".join(lines)


def run_all() -> dict[str, pd.DataFrame]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_comparisons: dict[str, pd.DataFrame] = {}
    for experiment_id in ("7A", "7B", "7C"):
        all_comparisons[experiment_id] = run_experiment(experiment_id)

    combined_comparison = pd.concat(all_comparisons.values(), ignore_index=True)
    combined_comparison.to_csv(OUTPUT_DIR / "cost_sensitivity_comparison.csv", index=False)

    combined_plans = pd.concat(
        [pd.read_csv(OUTPUT_DIR / f"cost_sensitivity_{eid.lower()}_recovery_plans.csv") for eid in all_comparisons],
        ignore_index=True,
    )
    combined_plans.to_csv(OUTPUT_DIR / "cost_sensitivity_recovery_plans.csv", index=False)

    report = format_markdown_report(all_comparisons)
    (OUTPUT_DIR / "cost_sensitivity_report.md").write_text(report)

    print(f"\nTASK 7 COMPLETE. Reports saved to: {OUTPUT_DIR.relative_to(REPO_ROOT)}")
    return all_comparisons


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Task 7 Cost Sensitivity Experiments (7A, 7B, 7C)."
    )
    parser.add_argument(
        "--experiment",
        choices=["7a", "7b", "7c", "all"],
        default="all",
        help="Which experiment to run (default: all).",
    )
    args = parser.parse_args()

    if args.experiment == "all":
        run_all()
    else:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        run_experiment(args.experiment.upper())


if __name__ == "__main__":
    main()
