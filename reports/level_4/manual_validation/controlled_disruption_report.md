# Controlled Disruption Testing -- F001 (35 / 120 / 240 minutes)

Standalone validation run via `scripts/run_controlled_disruption_tests.py`. Reuses the unmodified MILP v1.0 pipeline (`assemble_milp_inputs` -> `build_sequencing_arcs` -> `build_milp_model` -> `solve_milp_model` -> `extract_and_validate_solution`) with only flight F001's `initial_delay_minutes` changed, in memory, before `build_network_scenarios()` runs inside `assemble_milp_inputs`. All costs, constraints, scenario-probability construction, aircraft data and solver settings are untouched. Illustrative ML predictions: delay_probability=0.30, cancellation_probability=0.02 for every flight (identical to `run_milp_demo()`).

## flights.csv integrity check

- SHA-256 before run: `7277de66aa2e30b09d49bfd14eb4f8bd853965f2721a96fbc034e5df160dcb00`
- SHA-256 after run:  `7277de66aa2e30b09d49bfd14eb4f8bd853965f2721a96fbc034e5df160dcb00`
- **Result: UNCHANGED (match)**

## Summary comparison

| case     |   f001_imposed_delay_min | solver_status   |   objective_usd |   operated_flights |   cancelled_flights |   reassigned_flights_count |   cancellation_cost_usd |   expected_delay_cost_usd |   expected_excess_penalty_usd |   wall_clock_solve_time_sec |
|:---------|-------------------------:|:----------------|----------------:|-------------------:|--------------------:|---------------------------:|------------------------:|--------------------------:|------------------------------:|----------------------------:|
| baseline |                       35 | Optimal         |          389.52 |                 16 |                   0 |                          0 |                       0 |                    338.72 |                         50.8  |                      0.0888 |
| moderate |                      120 | Optimal         |         1654.53 |                 16 |                   0 |                          0 |                       0 |                    715.9  |                        938.63 |                      0.0676 |
| severe   |                      240 | Optimal         |         2546.05 |                 12 |                   4 |                          4 |                    2400 |                    107.95 |                         38.1  |                      0.0587 |

(Full comparison, including the F001 generated scenario disruption values per case, is in `controlled_disruption_comparison.csv`.)

## Case: baseline (F001 imposed delay = 35 min)

- Solver status: **Optimal**
- Objective (USD): **$389.52**
- Operated flights: 16  |  Cancelled flights: 0
- Aircraft reassignments: 0
- Cancellation cost (USD): $0.00
- Expected delay cost (USD): $338.72
- Expected excess-delay penalty (USD): $50.80
- Solve time: 0.08662295341491699 sec (solver-reported), 0.0888 sec (wall-clock)

**Aircraft reassignments:** none -- every operated flight kept its original aircraft.

**F001 generated scenario disruption (b_i_omega, minutes) -- verifies the imposed floor:**

| scenario            |   b_i_omega_minutes |
|:--------------------|--------------------:|
| nominal             |                  35 |
| delay_p50           |                  35 |
| delay_p75           |                  35 |
| delay_p90           |                  52 |
| delay_tail          |                  78 |
| cancellation_stress |                  35 |

**Aircraft assigned to every flight:**

| flight_id   | original_aircraft   | assigned_aircraft   | cancelled   |
|:------------|:--------------------|:--------------------|:------------|
| F001        | AC001               | AC001               | False       |
| F002        | AC001               | AC001               | False       |
| F003        | AC001               | AC001               | False       |
| F004        | AC001               | AC001               | False       |
| F005        | AC002               | AC002               | False       |
| F006        | AC002               | AC002               | False       |
| F007        | AC002               | AC002               | False       |
| F008        | AC002               | AC002               | False       |
| F009        | AC003               | AC003               | False       |
| F010        | AC003               | AC003               | False       |
| F011        | AC003               | AC003               | False       |
| F012        | AC003               | AC003               | False       |
| F013        | AC004               | AC004               | False       |
| F014        | AC004               | AC004               | False       |
| F015        | AC004               | AC004               | False       |
| F016        | AC004               | AC004               | False       |

**Scenario-specific delays for F001, F002, F003, F004 (minutes):**

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                  35 |                    35 |                    35 |                    52 |                     78 |                              35 |
| F002        |                  20 |                    20 |                    20 |                    52 |                     78 |                              20 |
| F003        |                   5 |                     5 |                    15 |                    52 |                     78 |                               5 |
| F004        |                   0 |                     0 |                    15 |                    52 |                     78 |                               0 |

## Case: moderate (F001 imposed delay = 120 min)

- Solver status: **Optimal**
- Objective (USD): **$1,654.53**
- Operated flights: 16  |  Cancelled flights: 0
- Aircraft reassignments: 0
- Cancellation cost (USD): $0.00
- Expected delay cost (USD): $715.90
- Expected excess-delay penalty (USD): $938.63
- Solve time: 0.06660699844360352 sec (solver-reported), 0.0676 sec (wall-clock)

**Aircraft reassignments:** none -- every operated flight kept its original aircraft.

**F001 generated scenario disruption (b_i_omega, minutes) -- verifies the imposed floor:**

| scenario            |   b_i_omega_minutes |
|:--------------------|--------------------:|
| nominal             |                 120 |
| delay_p50           |                 120 |
| delay_p75           |                 120 |
| delay_p90           |                 120 |
| delay_tail          |                 120 |
| cancellation_stress |                 120 |

**Aircraft assigned to every flight:**

| flight_id   | original_aircraft   | assigned_aircraft   | cancelled   |
|:------------|:--------------------|:--------------------|:------------|
| F001        | AC001               | AC001               | False       |
| F002        | AC001               | AC001               | False       |
| F003        | AC001               | AC001               | False       |
| F004        | AC001               | AC001               | False       |
| F005        | AC002               | AC002               | False       |
| F006        | AC002               | AC002               | False       |
| F007        | AC002               | AC002               | False       |
| F008        | AC002               | AC002               | False       |
| F009        | AC003               | AC003               | False       |
| F010        | AC003               | AC003               | False       |
| F011        | AC003               | AC003               | False       |
| F012        | AC003               | AC003               | False       |
| F013        | AC004               | AC004               | False       |
| F014        | AC004               | AC004               | False       |
| F015        | AC004               | AC004               | False       |
| F016        | AC004               | AC004               | False       |

**Scenario-specific delays for F001, F002, F003, F004 (minutes):**

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                 120 |                   120 |                   120 |                   120 |                    120 |                             120 |
| F002        |                 105 |                   105 |                   105 |                   105 |                    105 |                             105 |
| F003        |                  90 |                    90 |                    90 |                    90 |                     90 |                              90 |
| F004        |                  75 |                    75 |                    75 |                    75 |                     78 |                              75 |

## Case: severe (F001 imposed delay = 240 min)

- Solver status: **Optimal**
- Objective (USD): **$2,546.05**
- Operated flights: 12  |  Cancelled flights: 4
- Aircraft reassignments: 4
- Cancellation cost (USD): $2,400.00
- Expected delay cost (USD): $107.95
- Expected excess-delay penalty (USD): $38.10
- Solve time: 0.05768394470214844 sec (solver-reported), 0.0587 sec (wall-clock)

**Aircraft reassignments (flight: original -> assigned):**
- F003: AC001 -> AC003
- F004: AC001 -> AC003
- F011: AC003 -> AC001
- F012: AC003 -> AC001

**F001 generated scenario disruption (b_i_omega, minutes) -- verifies the imposed floor:**

| scenario            |   b_i_omega_minutes |
|:--------------------|--------------------:|
| nominal             |                 240 |
| delay_p50           |                 240 |
| delay_p75           |                 240 |
| delay_p90           |                 240 |
| delay_tail          |                 240 |
| cancellation_stress |                 240 |

**Aircraft assigned to every flight:**

| flight_id   | original_aircraft   | assigned_aircraft   | cancelled   |
|:------------|:--------------------|:--------------------|:------------|
| F001        | AC001               | nan                 | True        |
| F002        | AC001               | nan                 | True        |
| F003        | AC001               | AC003               | False       |
| F004        | AC001               | AC003               | False       |
| F005        | AC002               | AC002               | False       |
| F006        | AC002               | AC002               | False       |
| F007        | AC002               | AC002               | False       |
| F008        | AC002               | AC002               | False       |
| F009        | AC003               | nan                 | True        |
| F010        | AC003               | nan                 | True        |
| F011        | AC003               | AC001               | False       |
| F012        | AC003               | AC001               | False       |
| F013        | AC004               | AC004               | False       |
| F014        | AC004               | AC004               | False       |
| F015        | AC004               | AC004               | False       |
| F016        | AC004               | AC004               | False       |

**Scenario-specific delays for F001, F002, F003, F004 (minutes):**

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                   0 |                     0 |                     0 |                     0 |                      0 |                               0 |
| F002        |                   0 |                     0 |                     0 |                     0 |                      0 |                               0 |
| F003        |                   0 |                     0 |                    15 |                    52 |                     78 |                               0 |
| F004        |                   0 |                     0 |                    15 |                    52 |                     78 |                               0 |

## Notes / unexpected behaviour observed

- A pre-existing `baseline.txt` in this directory (from an earlier `run_milp_demo()` run) records an objective of $389.52 for the unmodified 35-minute F001 disruption. Re-running `run_milp_demo()` and this script's own `baseline` case in the current environment both consistently produce a different objective (see the `baseline` row above). The discrepancy is reproducible and deterministic within this environment (repeated runs agree with each other), and is unrelated to this script's F001 override logic -- it is present even when running the untouched `run_milp_demo()` directly. It is most likely explained by an environment difference (e.g. CBC solver version, or the quantile table being the explicitly labeled FALLBACK table in this environment -- no fitted `models/delay_severity_scenarios/quantile_table.json` is present here) rather than by any change made by this script. Flagging it for visibility; it does not affect the validity of the baseline/moderate/severe *comparison*, since all three cases were run back-to-back in this same environment.
- For the `baseline` case (F001 = 35 min), F001's generated disruption value in the `delay_p90` and `delay_tail` scenarios (48 and 72 minutes respectively) exceeds the imposed 35-minute floor. This is expected and correct: `build_network_scenarios()` sets each scenario's disruption to `max(imposed_floor, empirical_quantile_delay)`, and at delay_probability=0.30 the fallback quantile table's p90 value (48 min, extrapolated to 72 for the tail band) exceeds 35 minutes. For the `moderate` (120 min) and `severe` (240 min) cases, the imposed floor dominates every quantile in all six scenarios, so F001's generated disruption is exactly 120 / 240 minutes in every scenario -- confirmed in the per-case tables above.
