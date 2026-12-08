"""Task 8: Scalability Analysis for the MILP v1.0 airline disruption
recovery system (NOT a production module -- same status as
scripts/run_cost_sensitivity.py and the other scripts/run_*.py analyses
it follows in style).

WHAT THIS MEASURES
------------------
How the existing, UNMODIFIED MILP (src/optimization/milp_model.py,
milp_inputs.py, milp_arcs.py) behaves as the synthetic airline network
grows, across four configurations:

    Configuration   Flights   Aircraft
    Baseline        16        4
    Medium          32        8
    Large           64        16
    Extended        128       32

Each configuration keeps the SAME fixed ratio of 4 flights per aircraft as
the original 16-flight/4-aircraft network (data/synthetic/operations/), so
rotation length and fleet composition stay structurally comparable as the
network scales.

NETWORK GENERATION (reused, not reimplemented at the formulation level)
------------------------------------------------------------------------
Larger networks come from `generate_scaled_network` /
`build_scaled_milp_params`, added to
`src/optimization/generate_synthetic_network.py` for this task. That
generator follows the SAME structural conventions as the existing
16-flight baseline network (continuous airport-to-airport rotations,
alternating A320/B737 fleet types, a fixed turnaround buffer above
min_turnaround_min, unique IDs, a single operating date) and reuses the
existing `validate_network` check unmodified. The baseline network itself
(data/synthetic/operations/*.csv) is never read, written, or modified by
this script.

PIPELINE REUSE (not reimplemented)
-----------------------------------
Every configuration is solved via the exact unmodified pipeline used
throughout this codebase:
    assemble_milp_inputs -> build_sequencing_arcs -> build_milp_model
    -> solve_milp_model -> extract_and_validate_solution
No constraint, objective coefficient, scenario-probability construction,
or solver setting (CBC/COIN_CMD, 60s time limit, msg=False) is changed.
The MILP formulation itself (milp_model.py, milp_inputs.py, milp_arcs.py)
is not modified by this task.

IN-MEMORY OVERRIDES (production data is NEVER edited on disk)
-----------------------------------------------------------------
For each configuration, this script temporarily monkeypatches ALL FIVE
`src.optimization.milp_inputs` loader functions --
`load_aircraft`, `load_flights`, `load_milp_aircraft_params`,
`load_milp_flight_params`, `load_milp_model_params` -- to return the
generated in-memory network instead of reading
data/synthetic/operations/*.csv, using the same established
`unittest.mock.patch.object` technique as
scripts/run_cost_sensitivity.py and scripts/run_delay_threshold_sensitivity.py
(restored immediately after each configuration's `assemble_milp_inputs()`
call). This is a superset of what those scripts patch (they vary single
columns of the fixed 16-flight network; this script varies the whole
network, including aircraft count), but the technique and the untouched
`assemble_milp_inputs()` / `milp_inputs.py` code are identical.

ML predictions are the SAME illustrative placeholder used throughout this
codebase (delay_probability=0.30, cancellation_probability=0.02 for every
flight) -- NOT real DisruptionPredictor output -- applied uniformly across
every configuration so scenario construction is comparable as the network
grows. Illustrative USD cost coefficients (cancellation $600/flight,
ordinary delay $1.20/min, excess-delay penalty $6.00/min, 60-minute soft
threshold) are likewise held fixed at their production defaults for every
configuration (see `generate_synthetic_network.build_scaled_milp_params`).

METRICS RECORDED PER CONFIGURATION
-------------------------------------
- Flights, aircraft, sequencing arcs (`build_sequencing_arcs`).
- Decision variables and constraints: read directly off the built
  `pulp.LpProblem` (`len(model.variables())`, `len(model.constraints)`),
  before solving -- not estimated.
- Model construction time (`build_sequencing_arcs` + `build_milp_model`),
  measured separately from solver runtime
  (`solve_milp_model`'s own `solve_time_sec`, i.e. `LpSolveStats.time`).
- Total wall-clock runtime for the whole configuration (generation through
  validation).
- Solver status: `solve_milp_model`'s own classification (Optimal /
  Infeasible / Unbounded / Feasible / Error), PLUS the raw CBC/orloge
  status string (e.g. "Optimal", "TimeLimit") for finer-grained reporting
  of timeouts -- never a status inferred independently of these.
- Objective (USD) and MIP gap (%), read from `LpSolveStats.objective` /
  `.gap_rel`, ONLY when the solver returned a valid incumbent
  (`has_solution`); otherwise left as `None` -- never fabricated.
- Solution validation status: "passed" only if
  `extract_and_validate_solution` (which independently re-checks C1-C10
  and cross-checks the extracted objective against the solver's own
  value) completes without raising; "skipped_no_incumbent" when there is
  no incumbent to validate; "failed: <message>" if it raises.

A 60-second CBC time limit is used for every configuration, per spec. If
the largest configuration times out, that is recorded as-is (solver
status, raw status, and whatever incumbent/gap CBC reports) -- optimality
is never forced, and no failure here stops earlier/later configurations
from running.

OUTPUTS (reports/level_4/scalability/ -- this script's own directory):
  - scalability_results.csv   (one row per configuration, all metrics above)
  - scalability_report.md     (readable report; see module docstring of
    `build_markdown_report` for its required sections)
  - scalability_growth.png    (variables/constraints/arcs vs. flights)
  - scalability_runtime.png   (construction/solver runtime vs. flights)

Usage:
    python3 scripts/run_scalability_analysis.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from src.optimization.generate_synthetic_network import (  # noqa: E402
    build_scaled_milp_params,
    generate_scaled_network,
)

OUTPUT_DIR = REPO_ROOT / "reports" / "level_4" / "scalability"

# Task 8 configurations: fixed 4-flights-per-aircraft ratio, matching the
# baseline network's own rotation length.
CONFIGURATIONS: list[tuple[str, int, int]] = [
    ("Baseline", 16, 4),
    ("Medium", 32, 8),
    ("Large", 64, 16),
    ("Extended", 128, 32),
]

SEED = 42
TIME_LIMIT_SEC = 60.0

# Same illustrative ML predictions used by run_milp_demo() and every other
# script in this codebase -- NOT real DisruptionPredictor output.
DELAY_PROBABILITY = 0.30
CANCELLATION_PROBABILITY = 0.02

RESULT_COLUMNS = [
    "configuration", "num_flights", "num_aircraft", "num_arcs",
    "num_variables", "num_constraints",
    "model_construction_time_sec", "solver_runtime_sec", "total_runtime_sec",
    "solver_status", "solver_raw_status", "objective_usd", "mip_gap_pct",
    "validation_status", "error",
]


def _make_patched_loaders(aircraft_df, flights_df, aircraft_params_df, flight_params_df, model_params):
    """Build drop-in replacements for all five milp_inputs loader functions
    that return the generated in-memory network instead of reading
    data/synthetic/operations/*.csv. Matches the signature
    `(path=<default path>)` of the originals; `path` is accepted but
    ignored since there is no backing file for a generated network."""

    def _load_aircraft(path=None):
        return aircraft_df.copy()

    def _load_flights(path=None):
        return flights_df.copy()

    def _load_milp_aircraft_params(path=None):
        return aircraft_params_df.copy()

    def _load_milp_flight_params(path=None):
        return flight_params_df.copy()

    def _load_milp_model_params(path=None):
        return dict(model_params)

    return {
        "load_aircraft": _load_aircraft,
        "load_flights": _load_flights,
        "load_milp_aircraft_params": _load_milp_aircraft_params,
        "load_milp_flight_params": _load_milp_flight_params,
        "load_milp_model_params": _load_milp_model_params,
    }


def run_configuration(
    label: str,
    num_flights: int,
    num_aircraft: int,
    seed: int = SEED,
    time_limit_sec: float = TIME_LIMIT_SEC,
) -> dict:
    """Run one Task 8 configuration end-to-end and return its result row.

    Never raises: every phase (network generation, input assembly, model
    construction, solving, validation) is wrapped so a failure at any
    phase is recorded in the `error` / `validation_status` fields of the
    returned row rather than stopping the whole benchmark. Objective
    value, MIP gap, and validation status are only populated when the
    solver actually returned a valid incumbent -- never fabricated.
    """
    row = {col: None for col in RESULT_COLUMNS}
    row["configuration"] = label
    row["num_flights"] = num_flights
    row["num_aircraft"] = num_aircraft

    total_start = time.perf_counter()

    try:
        aircraft_df, flights_df = generate_scaled_network(num_flights, num_aircraft, seed=seed)
        aircraft_params_df, flight_params_df, model_params = build_scaled_milp_params(
            aircraft_df, flights_df
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"network_generation_failed: {exc}"
        row["total_runtime_sec"] = time.perf_counter() - total_start
        return row

    ml_predictions = pd.DataFrame({
        "flight_id": flights_df["flight_id"],
        "delay_probability": DELAY_PROBABILITY,
        "cancellation_probability": CANCELLATION_PROBABILITY,
    })

    patched = _make_patched_loaders(
        aircraft_df, flights_df, aircraft_params_df, flight_params_df, model_params
    )

    try:
        with patch.object(milp_inputs_mod, "load_aircraft", patched["load_aircraft"]), \
             patch.object(milp_inputs_mod, "load_flights", patched["load_flights"]), \
             patch.object(milp_inputs_mod, "load_milp_aircraft_params", patched["load_milp_aircraft_params"]), \
             patch.object(milp_inputs_mod, "load_milp_flight_params", patched["load_milp_flight_params"]), \
             patch.object(milp_inputs_mod, "load_milp_model_params", patched["load_milp_model_params"]):
            inputs = assemble_milp_inputs(ml_predictions)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"input_assembly_failed: {exc}"
        row["total_runtime_sec"] = time.perf_counter() - total_start
        return row

    try:
        construction_start = time.perf_counter()
        arcs = build_sequencing_arcs(inputs.flights, inputs.aircraft)
        model, variables = build_milp_model(inputs, arcs=arcs)
        row["num_arcs"] = len(arcs)
        row["num_variables"] = len(model.variables())
        row["num_constraints"] = len(model.constraints())
        row["model_construction_time_sec"] = time.perf_counter() - construction_start
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"model_construction_failed: {exc}"
        row["total_runtime_sec"] = time.perf_counter() - total_start
        return row

    try:
        solve_result = solve_milp_model(model, time_limit_sec=time_limit_sec, msg=False)
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"solve_failed: {exc}"
        row["total_runtime_sec"] = time.perf_counter() - total_start
        return row

    row["solver_status"] = solve_result.get("status")
    row["solver_runtime_sec"] = solve_result.get("solve_time_sec")

    raw_stats = solve_result.get("raw_stats")
    if raw_stats is not None:
        row["solver_raw_status"] = raw_stats.status_str
        gap_rel = raw_stats.gap_rel
        row["mip_gap_pct"] = float(gap_rel) * 100.0 if gap_rel is not None else None

    if solve_result.get("has_solution"):
        row["objective_usd"] = solve_result.get("objective_usd")
        try:
            summary = extract_and_validate_solution(model, variables, inputs, arcs, solve_result)
        except Exception as exc:  # noqa: BLE001
            row["validation_status"] = f"failed: {exc}"
        else:
            row["validation_status"] = "passed"
            # The independently re-derived objective from extraction/validation
            # (cross-checked against the solver's own value inside that
            # function) supersedes the raw solver-reported figure above.
            row["objective_usd"] = summary["objective_usd"]
    else:
        row["validation_status"] = "skipped_no_incumbent"

    row["total_runtime_sec"] = time.perf_counter() - total_start
    return row


def run_all_configurations() -> pd.DataFrame:
    rows = []
    for label, num_flights, num_aircraft in CONFIGURATIONS:
        print(f"\n--- Running configuration: {label} ({num_flights} flights, {num_aircraft} aircraft) ---")
        row = run_configuration(label, num_flights, num_aircraft)
        if row["error"]:
            print(f"  ERROR: {row['error']}")
        else:
            print(
                f"  arcs={row['num_arcs']} vars={row['num_variables']} "
                f"constraints={row['num_constraints']} "
                f"construction={row['model_construction_time_sec']:.3f}s "
                f"solve={row['solver_runtime_sec']:.3f}s "
                f"status={row['solver_status']} ({row['solver_raw_status']}) "
                f"objective={row['objective_usd']} "
                f"gap={row['mip_gap_pct']} validation={row['validation_status']}"
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_growth(results: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = results["num_flights"]
    for col, marker, label in [
        ("num_variables", "o", "Decision variables"),
        ("num_constraints", "s", "Constraints"),
        ("num_arcs", "^", "Sequencing arcs"),
    ]:
        ax.plot(x, results[col], marker=marker, label=label)
    ax.set_xlabel("Number of flights")
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    ax.set_title("Task 8: Model size growth vs. network size")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_runtime(results: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = results["num_flights"]
    ax.plot(x, results["model_construction_time_sec"], marker="o", label="Model construction time (s)")
    ax.plot(x, results["solver_runtime_sec"], marker="s", label="Solver runtime (s)")
    ax.axhline(TIME_LIMIT_SEC, color="red", linestyle="--", linewidth=1, label=f"{TIME_LIMIT_SEC:.0f}s solver time limit")
    ax.set_xlabel("Number of flights")
    ax.set_ylabel("Seconds")
    ax.set_title("Task 8: Runtime vs. network size")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_markdown_report(results: pd.DataFrame) -> str:
    """Build the Task 8 Markdown report covering, per spec: (1) how
    variables/constraints/arcs grow with network size, (2) how model
    construction and solver runtime change, (3) which configurations reach
    optimality, (4) whether any configuration reaches the time limit, (5)
    computational limitations, (6) whether the MILP appears practical for
    larger networks -- plus a compact benchmark table and an explicit
    synthetic-network disclaimer."""
    lines: list[str] = []
    lines.append("# Task 8: Scalability Analysis Report")
    lines.append("")
    lines.append(
        "Measures how the existing, UNMODIFIED MILP v1.0 formulation "
        "(`src/optimization/milp_model.py`, `milp_inputs.py`, `milp_arcs.py`) "
        "behaves as the synthetic airline network grows, across four "
        "configurations that keep the baseline network's 4-flights-per-aircraft "
        "ratio fixed: Baseline (16/4), Medium (32/8), Large (64/16), and "
        "Extended (128/32). See `scripts/run_scalability_analysis.py` for the "
        "full generation and benchmarking methodology."
    )
    lines.append("")
    lines.append(
        "**Important — synthetic networks only.** All four configurations are "
        "procedurally generated synthetic networks (see "
        "`src/optimization/generate_synthetic_network.generate_scaled_network`), "
        "not a real airline's operational schedule. These results characterize "
        "how this specific MILP implementation and this generator's network "
        "structure scale; they do NOT establish scalability on a real airline's "
        "complete operational schedule, which would differ in network topology, "
        "disruption patterns, and cost structure."
    )
    lines.append("")

    display_cols = [
        "configuration", "num_flights", "num_aircraft", "num_arcs",
        "num_variables", "num_constraints", "model_construction_time_sec",
        "solver_runtime_sec", "solver_status", "solver_raw_status",
        "objective_usd", "mip_gap_pct", "validation_status",
    ]
    lines.append("## Benchmark results")
    lines.append("")
    lines.append(results[display_cols].to_markdown(index=False))
    lines.append("")

    # --- Section 1: growth of variables/constraints/arcs ---
    lines.append("## 1. Growth of variables, constraints, and sequencing arcs")
    lines.append("")
    valid = results[results["error"].isna()]
    if len(valid) >= 2:
        first, last = valid.iloc[0], valid.iloc[-1]
        flight_ratio = last["num_flights"] / first["num_flights"]
        var_ratio = last["num_variables"] / first["num_variables"] if first["num_variables"] else float("nan")
        con_ratio = last["num_constraints"] / first["num_constraints"] if first["num_constraints"] else float("nan")
        arc_ratio = last["num_arcs"] / first["num_arcs"] if first["num_arcs"] else float("nan")
        lines.append(
            f"Flights grew {flight_ratio:.1f}x ({int(first['num_flights'])} -> "
            f"{int(last['num_flights'])}) from {first['configuration']} to "
            f"{last['configuration']}. Over the same range, decision variables "
            f"grew {var_ratio:.1f}x ({int(first['num_variables'])} -> "
            f"{int(last['num_variables'])}), constraints grew {con_ratio:.1f}x "
            f"({int(first['num_constraints'])} -> {int(last['num_constraints'])}), "
            f"and sequencing arcs grew {arc_ratio:.1f}x ({int(first['num_arcs'])} -> "
            f"{int(last['num_arcs'])}). Variables and constraints grow faster than "
            "flight count because the model's x/u/v variables and per-arc "
            "constraints scale with (flight x compatible-aircraft) pairs, and the "
            "scenario-dependent d/e variables scale with (flights x scenarios); "
            "sequencing arcs depend additionally on how many same-type flights are "
            "chronologically connectable, which is generator- and network-topology-"
            "dependent rather than a fixed multiple of flight count."
        )
    else:
        lines.append(
            "Fewer than two configurations produced a valid model; growth could "
            "not be characterized (see `error` column above)."
        )
    lines.append("")
    lines.append("![Model size growth](scalability_growth.png)")
    lines.append("")

    # --- Section 2: runtime ---
    lines.append("## 2. Model construction and solver runtime")
    lines.append("")
    if len(valid) >= 2:
        lines.append(
            valid[["configuration", "model_construction_time_sec", "solver_runtime_sec", "total_runtime_sec"]]
            .to_markdown(index=False)
        )
        lines.append("")
        lines.append(
            "Model construction time (building variables and constraints, before "
            "the solver runs) and solver runtime (CBC's own wall-clock time, "
            "`LpSolveStats.time`) are measured separately. Construction time "
            "scales with the number of variables and constraints built above; "
            "solver runtime depends additionally on how hard CBC's branch-and-cut "
            "search finds and proves optimality, which is not purely a function "
            "of model size."
        )
    else:
        lines.append("Insufficient successful configurations to characterize runtime trends.")
    lines.append("")
    lines.append("![Runtime vs. network size](scalability_runtime.png)")
    lines.append("")

    # --- Section 3 & 4: optimality / time limit ---
    lines.append("## 3. Optimality and time-limit behavior")
    lines.append("")
    optimal = valid[valid["solver_status"] == "Optimal"]
    not_optimal = valid[valid["solver_status"] != "Optimal"]
    if len(optimal) > 0:
        lines.append(
            f"Configurations reaching CBC `Optimal` status within the "
            f"{TIME_LIMIT_SEC:.0f}-second time limit: "
            f"{', '.join(optimal['configuration'].tolist())}."
        )
    else:
        lines.append(f"No configuration reached `Optimal` status within the {TIME_LIMIT_SEC:.0f}-second limit.")
    if len(not_optimal) > 0:
        for _, r in not_optimal.iterrows():
            gap_str = f"{r['mip_gap_pct']:.2f}%" if pd.notna(r["mip_gap_pct"]) else "unavailable"
            lines.append(
                f"- **{r['configuration']}**: solver status `{r['solver_status']}` "
                f"(raw: `{r['solver_raw_status']}`), solver runtime "
                f"{r['solver_runtime_sec']:.2f}s, MIP gap {gap_str}, "
                f"validation: {r['validation_status']}."
            )
    else:
        lines.append("Every configuration reached `Optimal` status; none hit the time limit.")
    lines.append("")

    # --- Section 5: computational limitations ---
    lines.append("## 5. Computational limitations")
    lines.append("")
    lines.append(
        "- This benchmark ran once per configuration (deterministic seed), on a "
        "single machine, with CBC (COIN_CMD) and a single 60-second time limit "
        "per solve -- no repeated trials, no parallel solving, and no solver "
        "parameter tuning (e.g. CBC cut/heuristic settings) beyond this "
        "codebase's existing defaults."
    )
    lines.append(
        "- The synthetic network generator fixes a 4-flights-per-aircraft "
        "rotation length and draws airport cycles from a pool of 16 airports; a "
        "real network's connectivity (hub-and-spoke concentration, aircraft-type "
        "mix, rotation length) could produce substantially more or fewer "
        "sequencing arcs and compatible pairs at the same flight count, which "
        "directly drives variable and constraint counts."
    )
    lines.append(
        "- ML predictions and scenario weights are the same illustrative flat "
        "placeholders used throughout this codebase "
        f"(delay_probability={DELAY_PROBABILITY}, "
        f"cancellation_probability={CANCELLATION_PROBABILITY} for every flight), "
        "not real model output -- they hold the 6-scenario structure fixed "
        "across configurations but do not reflect real disruption variety at "
        "larger scale."
    )
    lines.append(
        "- Objective and MIP gap are reported only when CBC returned a valid "
        "incumbent; a missing incumbent or an infeasible/unbounded status is "
        "never backfilled with a fabricated value."
    )
    lines.append("")

    # --- Section 6: practicality assessment ---
    lines.append("## 6. Is the current MILP practical for larger networks?")
    lines.append("")
    largest = valid.iloc[-1] if len(valid) else None
    if largest is not None and largest["solver_status"] == "Optimal":
        lines.append(
            f"Within this benchmark, the largest tested configuration "
            f"({largest['configuration']}: {int(largest['num_flights'])} flights, "
            f"{int(largest['num_aircraft'])} aircraft) reached `Optimal` in "
            f"{largest['solver_runtime_sec']:.2f}s, comfortably inside the "
            f"{TIME_LIMIT_SEC:.0f}-second limit. This suggests the current MILP, "
            "as formulated, remains practical at this synthetic scale, but "
            "extrapolating further requires re-running this same benchmark at "
            "larger sizes -- runtime for MILP branch-and-cut does not grow "
            "smoothly or predictably with problem size in general."
        )
    elif largest is not None:
        lines.append(
            f"The largest tested configuration ({largest['configuration']}: "
            f"{int(largest['num_flights'])} flights, {int(largest['num_aircraft'])} "
            f"aircraft) did NOT reach `Optimal` within the {TIME_LIMIT_SEC:.0f}-second "
            f"limit (status: `{largest['solver_status']}`, raw: "
            f"`{largest['solver_raw_status']}`). This indicates the current MILP "
            "formulation, solved with CBC under this time budget, is not practical "
            "as-is at this network size without either a longer time budget, a "
            "warm-start/decomposition strategy, or a commercial MIP solver -- "
            "exact conclusions about where the boundary lies would need "
            "additional configurations between the largest optimal and smallest "
            "non-optimal size tested here."
        )
    else:
        lines.append("No configuration completed successfully; practicality cannot be assessed from this run.")
    lines.append("")

    lines.append("## Reproducing this report")
    lines.append("")
    lines.append(
        "```\npython3 scripts/run_scalability_analysis.py\n```\n"
        "Outputs are written to `reports/level_4/scalability/` "
        "(`scalability_results.csv`, this report, and the two PNG plots above)."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = run_all_configurations()
    results.to_csv(OUTPUT_DIR / "scalability_results.csv", index=False)

    valid = results[results["error"].isna()]
    if len(valid) > 0:
        plot_growth(valid, OUTPUT_DIR / "scalability_growth.png")
        plot_runtime(valid, OUTPUT_DIR / "scalability_runtime.png")

    report = build_markdown_report(results)
    (OUTPUT_DIR / "scalability_report.md").write_text(report)

    print(f"\nTASK 8 COMPLETE. Reports saved to: {OUTPUT_DIR.relative_to(REPO_ROOT)}")
    print(results[["configuration", "num_flights", "solver_status", "objective_usd", "validation_status"]].to_string(index=False))


if __name__ == "__main__":
    main()
