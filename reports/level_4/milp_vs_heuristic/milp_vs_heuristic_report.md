# MILP vs Heuristic Recovery Benchmark Report

> [!NOTE]
> This is a small synthetic benchmark (16 flights, 4 aircraft) using illustrative USD and INR costs, not real-world airline savings.

## Methodology
- **Network**: 16-flight, 4-aircraft synthetic network (`data/synthetic/operations/flights.csv`, `aircraft.csv`).
- **Benchmark Cases**: In-memory override of `F001` `initial_delay_minutes`: `baseline` (35 min), `moderate` (120 min), `severe` (240 min). Original CSV files are untouched.
- **ML Consistency**: Fixed predictions generated once from `DisruptionPredictor` on `tests/fixtures/sample_or_demo_flights.csv` and held constant across all cases and both optimizers.
- **Shared Scenarios**: Both optimizers use the exact same six scenarios from `build_network_scenarios()` (`nominal`, `delay_p50`, `delay_p75`, `delay_p90`, `delay_tail`, `cancellation_stress`) with identical weights.
- **Common USD Evaluator** ([common_objective_evaluator.py](file:///Users/rksanjayaanand/Projects/AirRecover-AI/src/optimization/common_objective_evaluator.py)):
  $$C_{\text{common}} = 600 \sum_i y_i + \sum_\omega p_\omega \sum_i \left(1.20 \, d_{i,\omega} + 6.00 \, \max(0, d_{i,\omega} - 60)\right)$$
  Heuristic INR intervention costs are reported separately and never converted to or combined with USD.

## Results Summary

| Case | Optimizer | Status / Feasibility | Common Expected USD | Cancel Cost (USD) | Delay Cost (USD) | Excess Penalty (USD) | Heuristic Cost (INR) | Operated | Cancelled | Reassigned | Expected Delay (min) | Runtime (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **baseline** (35m) | MILP | Optimal | \$774.28 | \$0.00 | \$431.69 | \$342.58 | 0 | 16 | 0 | 0 | 359.75 | 0.1003 |
| **baseline** (35m) | Heuristic | Feasible (static) | \$607.86 | \$0.00 | \$278.92 | \$328.94 | 17,000 | 16 | 0 | 0 | 232.44 | 0.8895 |
| **moderate** (120m) | MILP | Optimal | \$2,005.17 | \$0.00 | \$796.02 | \$1,209.15 | 0 | 16 | 0 | 0 | 663.35 | 0.0975 |
| **moderate** (120m) | Heuristic | Feasible (static) | \$1,194.36 | \$0.00 | \$518.20 | \$676.15 | 24,000 | 16 | 0 | 0 | 431.84 | 0.8959 |
| **severe** (240m) | MILP | Optimal | \$2,877.97 | \$2,400.00 | \$190.24 | \$287.72 | 0 | 12 | 4 | 4 | 158.54 | 0.0952 |
| **severe** (240m) | Heuristic | Feasible (static) | \$4,191.27 | \$0.00 | \$1,070.99 | \$3,120.28 | 24,000 | 16 | 0 | 0 | 892.49 | 0.8977 |

## Key Findings
1. **MILP does not uniformly dominate**: In `baseline` and `moderate` cases, the heuristic achieves lower common expected USD (\$607.86 vs \$774.28; \$1,194.36 vs \$2,005.17) because it can deploy ground-handling mitigation actions (at INR 17,000–24,000) that reduce turnaround and propagated delays, whereas MILP v1.0 has no ground-handling mitigation actions.
2. **MILP excels under severe disruption**: In `severe` (240 min), MILP achieves \$2,877.97 vs Heuristic \$4,191.27 (a \$1,313.30 reduction) by cancelling 4 flights and reassigning 4 flights, avoiding \$3,120.28 in excess-delay penalties.
3. **Runtime**: MILP solves to proven optimality in ~0.10s per case; the heuristic brute-force enumeration takes ~0.89s per case.
4. **Feasibility & Decision-Space Differences**: Direct comparison of native objectives is invalid because the heuristic mixes delay minutes with INR intervention costs. Static heuristic validation checks fixed-rotation continuity and minimum turnaround, whereas MILP enforces C1–C10 across all scenarios.

## Artifacts
- [milp_vs_heuristic_comparison.csv](file:///Users/rksanjayaanand/Projects/AirRecover-AI/reports/level_4/milp_vs_heuristic/milp_vs_heuristic_comparison.csv)
- [milp_vs_heuristic_scenario_results.csv](file:///Users/rksanjayaanand/Projects/AirRecover-AI/reports/level_4/milp_vs_heuristic/milp_vs_heuristic_scenario_results.csv)
- [milp_vs_heuristic_recovery_plans.csv](file:///Users/rksanjayaanand/Projects/AirRecover-AI/reports/level_4/milp_vs_heuristic/milp_vs_heuristic_recovery_plans.csv)
