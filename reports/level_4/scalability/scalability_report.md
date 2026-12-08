# Task 8: Scalability Analysis Report

Measures how the existing, UNMODIFIED MILP v1.0 formulation (`src/optimization/milp_model.py`, `milp_inputs.py`, `milp_arcs.py`) behaves as the synthetic airline network grows, across four configurations that keep the baseline network's 4-flights-per-aircraft ratio fixed: Baseline (16/4), Medium (32/8), Large (64/16), and Extended (128/32). See `scripts/run_scalability_analysis.py` for the full generation and benchmarking methodology.

**Important — synthetic networks only.** All four configurations are procedurally generated synthetic networks (see `src/optimization/generate_synthetic_network.generate_scaled_network`), not a real airline's operational schedule. These results characterize how this specific MILP implementation and this generator's network structure scale; they do NOT establish scalability on a real airline's complete operational schedule, which would differ in network topology, disruption patterns, and cost structure.

## Benchmark results

| configuration   |   num_flights |   num_aircraft |   num_arcs |   num_variables |   num_constraints |   model_construction_time_sec |   solver_runtime_sec | solver_status   | solver_raw_status   |   objective_usd |   mip_gap_pct | validation_status   |
|:----------------|--------------:|---------------:|-----------:|----------------:|------------------:|------------------------------:|---------------------:|:----------------|:--------------------|----------------:|--------------:|:--------------------|
| Baseline        |            16 |              4 |         34 |             338 |               708 |                     0.0105983 |            0.0308411 | Optimal         | Optimal             |         409.837 |   1.13732e-12 | passed              |
| Medium          |            32 |              8 |        152 |             952 |              2496 |                     0.0306065 |            0.065598  | Optimal         | Optimal             |         728.752 |   3.44765e-12 | passed              |
| Large           |            64 |             16 |        792 |            3160 |             10224 |                     0.125211  |            1.15767   | Optimal         | Optimal             |        1339.6   |   7.02694e-12 | passed              |
| Extended        |           128 |             32 |       5120 |           12928 |             50880 |                     0.868276  |           59.6544    | Feasible        | TimeLimit           |        2738.44  |  18.1833      | passed              |

## 1. Growth of variables, constraints, and sequencing arcs

Flights grew 8.0x (16 -> 128) from Baseline to Extended. Over the same range, decision variables grew 38.2x (338 -> 12928), constraints grew 71.9x (708 -> 50880), and sequencing arcs grew 150.6x (34 -> 5120). Variables and constraints grow faster than flight count because the model's x/u/v variables and per-arc constraints scale with (flight x compatible-aircraft) pairs, and the scenario-dependent d/e variables scale with (flights x scenarios); sequencing arcs depend additionally on how many same-type flights are chronologically connectable, which is generator- and network-topology-dependent rather than a fixed multiple of flight count.

![Model size growth](scalability_growth.png)

## 2. Model construction and solver runtime

| configuration   |   model_construction_time_sec |   solver_runtime_sec |   total_runtime_sec |
|:----------------|------------------------------:|---------------------:|--------------------:|
| Baseline        |                     0.0105983 |            0.0308411 |           0.0608809 |
| Medium          |                     0.0306065 |            0.065598  |           0.146331  |
| Large           |                     0.125211  |            1.15767   |           1.39236   |
| Extended        |                     0.868276  |           59.6544    |          61.1377    |

Model construction time (building variables and constraints, before the solver runs) and solver runtime (CBC's own wall-clock time, `LpSolveStats.time`) are measured separately. Construction time scales with the number of variables and constraints built above; solver runtime depends additionally on how hard CBC's branch-and-cut search finds and proves optimality, which is not purely a function of model size.

![Runtime vs. network size](scalability_runtime.png)

## 3. Optimality and time-limit behavior

Configurations reaching CBC `Optimal` status within the 60-second time limit: Baseline, Medium, Large.
- **Extended**: solver status `Feasible` (raw: `TimeLimit`), solver runtime 59.65s, MIP gap 18.18%, validation: passed.

## 5. Computational limitations

- This benchmark ran once per configuration (deterministic seed), on a single machine, with CBC (COIN_CMD) and a single 60-second time limit per solve -- no repeated trials, no parallel solving, and no solver parameter tuning (e.g. CBC cut/heuristic settings) beyond this codebase's existing defaults.
- The synthetic network generator fixes a 4-flights-per-aircraft rotation length and draws airport cycles from a pool of 16 airports; a real network's connectivity (hub-and-spoke concentration, aircraft-type mix, rotation length) could produce substantially more or fewer sequencing arcs and compatible pairs at the same flight count, which directly drives variable and constraint counts.
- ML predictions and scenario weights are the same illustrative flat placeholders used throughout this codebase (delay_probability=0.3, cancellation_probability=0.02 for every flight), not real model output -- they hold the 6-scenario structure fixed across configurations but do not reflect real disruption variety at larger scale.
- Objective and MIP gap are reported only when CBC returned a valid incumbent; a missing incumbent or an infeasible/unbounded status is never backfilled with a fabricated value.

## 6. Is the current MILP practical for larger networks?

The largest tested configuration (Extended: 128 flights, 32 aircraft) did NOT reach `Optimal` within the 60-second limit (status: `Feasible`, raw: `TimeLimit`). This indicates the current MILP formulation, solved with CBC under this time budget, is not practical as-is at this network size without either a longer time budget, a warm-start/decomposition strategy, or a commercial MIP solver -- exact conclusions about where the boundary lies would need additional configurations between the largest optimal and smallest non-optimal size tested here.

## Reproducing this report

```
python3 scripts/run_scalability_analysis.py
```
Outputs are written to `reports/level_4/scalability/` (`scalability_results.csv`, this report, and the two PNG plots above).
