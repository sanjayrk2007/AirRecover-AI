# Task 7: Cost Sensitivity Analysis Report

Studies how the MILP v1.0 recovery plan and objective respond to the three illustrative USD cost coefficients in the objective (`set_milp_objective` in `src/optimization/milp_model.py`): cancellation cost, ordinary delay cost, and the excess-delay penalty beyond the 60-minute soft threshold. One coefficient is varied per experiment; the other two, every operational input, the ML predictions, and the stochastic scenario set are held fixed at their established baseline across all nine configurations (see `scripts/run_cost_sensitivity.py` docstring for the full setup).

**Baseline (production default):** cancellation = \$600.00/flight, ordinary delay = \$1.20/min, excess-delay penalty = \$6.00/min beyond 60 min. **Controlled disruption:** F001 `initial_delay_minutes` = 120 (the same "moderate" case used throughout this codebase); every other flight keeps its existing schedule.

Every configuration is solved to CBC `Optimal` status via the unmodified `assemble_milp_inputs -> build_sequencing_arcs -> build_milp_model -> solve_milp_model -> extract_and_validate_solution` pipeline, and its objective is independently reconciled against `common_objective_evaluator.evaluate_common_usd_objective` (a separately implemented evaluation function) to within $0.01. No configuration failed either check.

## 7A: Cancellation cost ($/flight)

| condition                  |   objective_usd |   cancellation_component_usd |   expected_delay_component_usd |   expected_excess_component_usd |   cancelled_flights |   reassigned_flights |   expected_total_delay_min |   expected_excess_delay_min |   wall_clock_solve_time_sec |
|:---------------------------|----------------:|-----------------------------:|-------------------------------:|--------------------------------:|--------------------:|---------------------:|---------------------------:|----------------------------:|----------------------------:|
| cancellation_cost_usd_300  |         1346.05 |                         1200 |                        107.951 |                         38.1024 |                   4 |                    4 |                    89.9593 |                      6.3504 |                      0.0701 |
| cancellation_cost_usd_600  |         1654.53 |                            0 |                        715.899 |                        938.632  |                   0 |                    0 |                   596.582  |                    156.439  |                      0.0699 |
| cancellation_cost_usd_1200 |         1654.53 |                            0 |                        715.899 |                        938.632  |                   0 |                    0 |                   596.582  |                    156.439  |                      0.0591 |

As `cancellation_cost_usd` rises from \$300 to \$1200, the optimizer's own quantity most directly priced by that coefficient (cancelled flights) is **non-increasing** ([4, 0, 0]), and total objective cost rises from $1,346.05 to $1,654.53. This is the expected direction for a cost-minimizing MILP: raising the price of an action weakly discourages that action, holding every other price fixed.

## 7B: Ordinary delay cost ($/min)

| condition                  |   objective_usd |   cancellation_component_usd |   expected_delay_component_usd |   expected_excess_component_usd |   cancelled_flights |   reassigned_flights |   expected_total_delay_min |   expected_excess_delay_min |   wall_clock_solve_time_sec |
|:---------------------------|----------------:|-----------------------------:|-------------------------------:|--------------------------------:|--------------------:|---------------------:|---------------------------:|----------------------------:|----------------------------:|
| delay_cost_per_min_usd_0.6 |         1296.58 |                            0 |                        357.949 |                         938.632 |                   0 |                    0 |                    596.582 |                     156.439 |                      0.0733 |
| delay_cost_per_min_usd_1.2 |         1654.53 |                            0 |                        715.899 |                         938.632 |                   0 |                    0 |                    596.582 |                     156.439 |                      0.0669 |
| delay_cost_per_min_usd_2.4 |         2370.43 |                            0 |                       1431.8   |                         938.632 |                   0 |                    0 |                    596.582 |                     156.439 |                      0.0745 |

As `delay_cost_per_min_usd` rises from \$0.6 to \$2.4, the optimizer's own quantity most directly priced by that coefficient (expected total delay (min)) is **non-increasing** ([596.5823, 596.5823, 596.5823]), and total objective cost rises from $1,296.58 to $2,370.43. This is the expected direction for a cost-minimizing MILP: raising the price of an action weakly discourages that action, holding every other price fixed.

## 7C: Excess-delay penalty ($/min beyond 60 min)

| condition                           |   objective_usd |   cancellation_component_usd |   expected_delay_component_usd |   expected_excess_component_usd |   cancelled_flights |   reassigned_flights |   expected_total_delay_min |   expected_excess_delay_min |   wall_clock_solve_time_sec |
|:------------------------------------|----------------:|-----------------------------:|-------------------------------:|--------------------------------:|--------------------:|---------------------:|---------------------------:|----------------------------:|----------------------------:|
| excess_delay_penalty_per_min_usd_3  |         1185.21 |                            0 |                        715.899 |                        469.316  |                   0 |                    0 |                   596.582  |                    156.439  |                      0.0665 |
| excess_delay_penalty_per_min_usd_6  |         1654.53 |                            0 |                        715.899 |                        938.632  |                   0 |                    0 |                   596.582  |                    156.439  |                      0.0705 |
| excess_delay_penalty_per_min_usd_12 |         2584.16 |                         2400 |                        107.951 |                         76.2048 |                   4 |                    4 |                    89.9593 |                      6.3504 |                      0.0833 |

As `excess_delay_penalty_per_min_usd` rises from \$3 to \$12, the optimizer's own quantity most directly priced by that coefficient (expected excess delay (min)) is **non-increasing** ([156.4386, 156.4386, 6.3504]), and total objective cost rises from $1,185.21 to $2,584.16. This is the expected direction for a cost-minimizing MILP: raising the price of an action weakly discourages that action, holding every other price fixed.

## Limitations

- All costs are illustrative synthetic USD placeholders approved for this codebase's Milestone 1 scope (see `data/synthetic/operations/milp_model_params.json`), not real airline operating costs; absolute dollar figures should not be cited as real-world savings or losses.
- The network is a small synthetic 16-flight / 4-aircraft instance with a single controlled disruption (F001). Sensitivity patterns here characterize this instance and this disruption, not airline operations in general.
- Only one flight's initial disruption is varied from the baseline synthetic schedule; most of the network's own `initial_delay_minutes` values are unperturbed, so the delay- and excess-cost sweeps (7B, 7C) have a narrower range of realized delay to act on than a more widely disrupted network would.
- Monotonicity is checked per-coefficient against the specific quantity that coefficient prices (cancellations for 7A, expected total delay for 7B, expected excess delay for 7C); it is a property of exact cost-minimizing optima under a fixed feasible region and does not by itself establish monotonicity of every other reported field (e.g. reassignments), which can move non-monotonically as the optimizer trades off between cancellation, reassignment and delay-absorption.
- Each configuration is solved independently to CBC `Optimal` within a 60-second time limit; no configuration in this analysis required the full time limit, but a much larger network could.
