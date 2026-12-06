# Delay-Threshold Sensitivity Analysis (L = 30 / 60 / 90 / 120 minutes)

Standalone experiment run via `scripts/run_delay_threshold_sensitivity.py`. Studies how the MILP v1.0 recovery plan and objective change as the preferred-delay SOFT threshold `L_i` (C9: `d[i,omega] <= L_i*(1-y[i]) + e[i,omega]`) is varied, on the moderate controlled-disruption case (F001 `initial_delay_minutes` = 120, all other flights unchanged). Reuses the unmodified MILP v1.0 pipeline end-to-end (`assemble_milp_inputs` -> `build_sequencing_arcs` -> `build_milp_model` -> `solve_milp_model` -> `extract_and_validate_solution`) and the unmodified aircraft-rotation validation functions from `scripts/validate_aircraft_rotations.py`. All costs ($1.20/min ordinary delay, $6.00/min excess-delay penalty, $600/flight cancellation), constraints, scenario-probability construction, aircraft data, and solver settings (COIN_CMD/CBC, 60s time limit) are identical across all four cases and identical to every other script in this codebase. Illustrative ML predictions: delay_probability=0.30, cancellation_probability=0.02 for every flight.

**Production default is unaffected:** `data/synthetic/operations/milp_flight_params.csv` still specifies `max_permitted_delay_min = 60` for every flight on disk; the threshold is overridden only in memory, per case, via a temporary monkeypatch of `milp_inputs.load_milp_flight_params` (restored immediately after `assemble_milp_inputs()` returns), using the same established technique as the existing F001-disruption override.

## Data integrity checks

- flights.csv SHA-256 before run:  `7277de66aa2e30b09d49bfd14eb4f8bd853965f2721a96fbc034e5df160dcb00`
- flights.csv SHA-256 after run:   `7277de66aa2e30b09d49bfd14eb4f8bd853965f2721a96fbc034e5df160dcb00`
- **flights.csv: UNCHANGED (match)**
- aircraft.csv SHA-256 before run: `44a258a2bfffcb62ccb5494036797d25a8e6424485691e90f94e451a0ddd9a70`
- aircraft.csv SHA-256 after run:  `44a258a2bfffcb62ccb5494036797d25a8e6424485691e90f94e451a0ddd9a70`
- **aircraft.csv: UNCHANGED (match)**
- **Scenario weights (p_omega) identical across all four threshold cases: YES** (expected: scenario weights depend only on flights + ml_predictions, never on L_i).

Reference scenario weights (identical in every case):

- nominal: 0.686000
- delay_p50: 0.147000
- delay_p75: 0.073500
- delay_p90: 0.044100
- delay_tail: 0.029400
- cancellation_stress: 0.020000

## Summary comparison

|   threshold_min |   f001_direct_excess_before_propagation_min | solver_status   |   objective_usd |   operated_flights |   cancelled_flights |   reassigned_flights_count |   cancellation_cost_usd |   expected_delay_cost_usd |   expected_excess_penalty_usd |   rotation_violations |   rotation_missing_information |   flight_check_failures |
|----------------:|--------------------------------------------:|:----------------|----------------:|-------------------:|--------------------:|---------------------------:|------------------------:|--------------------------:|------------------------------:|----------------------:|-------------------------------:|------------------------:|
|              30 |                                          90 | Optimal         |         2679.41 |                 12 |                   4 |                          4 |                    2400 |                   107.951 |                       171.461 |                     0 |                              0 |                       0 |
|              60 |                                          60 | Optimal         |         1654.53 |                 16 |                   0 |                          0 |                       0 |                   715.899 |                       938.632 |                     0 |                              0 |                       0 |
|              90 |                                          30 | Optimal         |          985.9  |                 16 |                   0 |                          0 |                       0 |                   715.899 |                       270     |                     0 |                              0 |                       0 |
|             120 |                                           0 | Optimal         |          715.9  |                 16 |                   0 |                          0 |                       0 |                   715.899 |                         0     |                     0 |                              0 |                       0 |

(Full comparison, including per-case F001 generated scenario disruption values and solve timing, is in `delay_threshold_comparison.csv`.)

**All four cases reached solver status Optimal: YES.**

## Does the threshold change the recovery decisions?

**First-stage decisions (aircraft assignment / cancellation) DIFFER across thresholds in this experiment** -- see the per-case assignment tables below for exactly which flights/aircraft/cancellations change.

Objective by threshold: L=30: $2,679.41, L=60: $1,654.53, L=90: $985.90, L=120: $715.90

## Why excess-delay penalties change with the threshold

C9 (`d[i,omega] <= L_i*(1-y[i]) + e[i,omega]`) only shifts where a given amount of delay is charged in the objective: a lower L_i forces more of the SAME `d[i,omega]` to be accounted as excess delay `e[i,omega]` (at $6.00/min) rather than ordinary delay (at $1.20/min), since `e[i,omega] >= d[i,omega] - L_i*(1-y[i])`. It does not, by itself, change `d[i,omega]` -- the actual departure delay in each scenario is still governed by C7 (initial availability), C8 (turnaround propagation) and C10 (initial disruption floor), none of which reference L_i. The lower L_i therefore raises the *cost* of a given delay outcome without necessarily changing the outcome itself, UNLESS the resulting cost increase is large enough to flip the optimizer's aircraft-assignment or cancellation decision (observed above: it WAS large enough for at least one threshold here.)

## Why reported scenario-weighted costs can differ from the naive per-flight figure

F001's *direct* excess delay before any network effects is simply `max(0, 120 - L_i)` minutes (90 / 60 / 30 / 0 at L = 30 / 60 / 90 / 120) -- but the reported `expected_excess_penalty_usd` is NOT `0.30 * $6.00 * (that number)` for three compounding reasons: (1) it is a PROBABILITY-WEIGHTED expectation over all six scenarios (nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress), each with its own weight and its own generated disruption value for F001 (and for every other flight); (2) C8 propagates F001's delay forward to every downstream flight on the same aircraft rotation in every scenario, so other flights also accrue (possibly excess) delay purely as a consequence of F001's disruption; (3) the MILP optimizes the full network jointly across all 16 flights and all six scenarios simultaneously -- it may reassign aircraft or (in more severe cases) cancel flights specifically to avoid accumulating excess-delay penalty, which a single-flight calculation cannot anticipate.

## Per-threshold detail

### L = 30 minutes

- Solver status: **Optimal**
- Objective (USD): **$2,679.41**
- Operated flights: 12  |  Cancelled flights: 4
- Aircraft reassignments: 4
- Cancellation cost (USD): $2,400.00
- Expected ordinary delay cost (USD): $107.9512
- Expected excess-delay penalty (USD): $171.4608
- F001 direct excess before propagation: 90 min (= max(0, 120 - 30))
- Rotation validation: 0 VIOLATION leg-rows, 0 MISSING_INFORMATION leg-rows, 0 flight-level check failures (single-assignment / type-compatibility / home-base, across all six scenarios)

**Aircraft reassignments (flight: original -> assigned):**
- F003: AC001 -> AC003
- F004: AC001 -> AC003
- F011: AC003 -> AC001
- F012: AC003 -> AC001

**F001 generated scenario disruption (b_i_omega, minutes):**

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

**Scenario-specific delay and excess-delay for F001, F002, F003, F004 (minutes):**

_Delay (d[i,omega]):_

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                   0 |                     0 |                     0 |                     0 |                      0 |                               0 |
| F002        |                   0 |                     0 |                     0 |                     0 |                      0 |                               0 |
| F003        |                   0 |                     0 |                    15 |                    52 |                     78 |                               0 |
| F004        |                   0 |                     0 |                    15 |                    52 |                     78 |                               0 |

_Excess delay (e[i,omega]):_

| flight_id   |   excess_delay_nominal_min |   excess_delay_delay_p50_min |   excess_delay_delay_p75_min |   excess_delay_delay_p90_min |   excess_delay_delay_tail_min |   excess_delay_cancellation_stress_min |
|:------------|---------------------------:|-----------------------------:|-----------------------------:|-----------------------------:|------------------------------:|---------------------------------------:|
| F001        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |
| F002        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |
| F003        |                          0 |                            0 |                            0 |                           22 |                            48 |                                      0 |
| F004        |                          0 |                            0 |                            0 |                           22 |                            48 |                                      0 |

### L = 60 minutes

- Solver status: **Optimal**
- Objective (USD): **$1,654.53**
- Operated flights: 16  |  Cancelled flights: 0
- Aircraft reassignments: 0
- Cancellation cost (USD): $0.00
- Expected ordinary delay cost (USD): $715.8988
- Expected excess-delay penalty (USD): $938.6316
- F001 direct excess before propagation: 60 min (= max(0, 120 - 60))
- Rotation validation: 0 VIOLATION leg-rows, 0 MISSING_INFORMATION leg-rows, 0 flight-level check failures (single-assignment / type-compatibility / home-base, across all six scenarios)

**Aircraft reassignments:** none -- every operated flight kept its original aircraft.

**F001 generated scenario disruption (b_i_omega, minutes):**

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

**Scenario-specific delay and excess-delay for F001, F002, F003, F004 (minutes):**

_Delay (d[i,omega]):_

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                 120 |                   120 |                   120 |                   120 |                    120 |                             120 |
| F002        |                 105 |                   105 |                   105 |                   105 |                    105 |                             105 |
| F003        |                  90 |                    90 |                    90 |                    90 |                     90 |                              90 |
| F004        |                  75 |                    75 |                    75 |                    75 |                     78 |                              75 |

_Excess delay (e[i,omega]):_

| flight_id   |   excess_delay_nominal_min |   excess_delay_delay_p50_min |   excess_delay_delay_p75_min |   excess_delay_delay_p90_min |   excess_delay_delay_tail_min |   excess_delay_cancellation_stress_min |
|:------------|---------------------------:|-----------------------------:|-----------------------------:|-----------------------------:|------------------------------:|---------------------------------------:|
| F001        |                         60 |                           60 |                           60 |                           60 |                            60 |                                     60 |
| F002        |                         45 |                           45 |                           45 |                           45 |                            45 |                                     45 |
| F003        |                         30 |                           30 |                           30 |                           30 |                            30 |                                     30 |
| F004        |                         15 |                           15 |                           15 |                           15 |                            18 |                                     15 |

### L = 90 minutes

- Solver status: **Optimal**
- Objective (USD): **$985.90**
- Operated flights: 16  |  Cancelled flights: 0
- Aircraft reassignments: 0
- Cancellation cost (USD): $0.00
- Expected ordinary delay cost (USD): $715.8988
- Expected excess-delay penalty (USD): $270.0000
- F001 direct excess before propagation: 30 min (= max(0, 120 - 90))
- Rotation validation: 0 VIOLATION leg-rows, 0 MISSING_INFORMATION leg-rows, 0 flight-level check failures (single-assignment / type-compatibility / home-base, across all six scenarios)

**Aircraft reassignments:** none -- every operated flight kept its original aircraft.

**F001 generated scenario disruption (b_i_omega, minutes):**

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

**Scenario-specific delay and excess-delay for F001, F002, F003, F004 (minutes):**

_Delay (d[i,omega]):_

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                 120 |                   120 |                   120 |                   120 |                    120 |                             120 |
| F002        |                 105 |                   105 |                   105 |                   105 |                    105 |                             105 |
| F003        |                  90 |                    90 |                    90 |                    90 |                     90 |                              90 |
| F004        |                  75 |                    75 |                    75 |                    75 |                     78 |                              75 |

_Excess delay (e[i,omega]):_

| flight_id   |   excess_delay_nominal_min |   excess_delay_delay_p50_min |   excess_delay_delay_p75_min |   excess_delay_delay_p90_min |   excess_delay_delay_tail_min |   excess_delay_cancellation_stress_min |
|:------------|---------------------------:|-----------------------------:|-----------------------------:|-----------------------------:|------------------------------:|---------------------------------------:|
| F001        |                         30 |                           30 |                           30 |                           30 |                            30 |                                     30 |
| F002        |                         15 |                           15 |                           15 |                           15 |                            15 |                                     15 |
| F003        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |
| F004        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |

### L = 120 minutes

- Solver status: **Optimal**
- Objective (USD): **$715.90**
- Operated flights: 16  |  Cancelled flights: 0
- Aircraft reassignments: 0
- Cancellation cost (USD): $0.00
- Expected ordinary delay cost (USD): $715.8988
- Expected excess-delay penalty (USD): $0.0000
- F001 direct excess before propagation: 0 min (= max(0, 120 - 120))
- Rotation validation: 0 VIOLATION leg-rows, 0 MISSING_INFORMATION leg-rows, 0 flight-level check failures (single-assignment / type-compatibility / home-base, across all six scenarios)

**Aircraft reassignments:** none -- every operated flight kept its original aircraft.

**F001 generated scenario disruption (b_i_omega, minutes):**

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

**Scenario-specific delay and excess-delay for F001, F002, F003, F004 (minutes):**

_Delay (d[i,omega]):_

| flight_id   |   delay_nominal_min |   delay_delay_p50_min |   delay_delay_p75_min |   delay_delay_p90_min |   delay_delay_tail_min |   delay_cancellation_stress_min |
|:------------|--------------------:|----------------------:|----------------------:|----------------------:|-----------------------:|--------------------------------:|
| F001        |                 120 |                   120 |                   120 |                   120 |                    120 |                             120 |
| F002        |                 105 |                   105 |                   105 |                   105 |                    105 |                             105 |
| F003        |                  90 |                    90 |                    90 |                    90 |                     90 |                              90 |
| F004        |                  75 |                    75 |                    75 |                    75 |                     78 |                              75 |

_Excess delay (e[i,omega]):_

| flight_id   |   excess_delay_nominal_min |   excess_delay_delay_p50_min |   excess_delay_delay_p75_min |   excess_delay_delay_p90_min |   excess_delay_delay_tail_min |   excess_delay_cancellation_stress_min |
|:------------|---------------------------:|-----------------------------:|-----------------------------:|-----------------------------:|------------------------------:|---------------------------------------:|
| F001        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |
| F002        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |
| F003        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |
| F004        |                          0 |                            0 |                            0 |                            0 |                             0 |                                      0 |

## Best threshold (illustrative objective only)

Under the stated illustrative USD objective alone, **L = 120 minutes** gives the lowest objective ($715.90) among the four cases tested. This is a statement about this synthetic cost-accounting experiment only -- it is NOT a claim that any particular threshold is universally optimal or operationally best. A lower L_i mechanically reclassifies more delay minutes as "excess" (at the higher $6.00/min rate) for the same actual delay outcome, so -- absent a change in actual assignment/cancellation decisions (see above) -- objective is generally non-decreasing as L_i decreases; this experiment's four points are consistent with that.

## Assumptions and limitations

- All USD costs ($1.20/min ordinary delay, $6.00/min excess-delay penalty, $600/flight cancellation) are SYNTHETIC illustrative placeholders (see `data/synthetic/operations/milp_model_params.json`), not real airline operating costs.
- The flight network, aircraft fleet, and disruption scenarios are synthetic (16 flights, single operating day).
- Flight block time (scheduled_arrival - scheduled_departure) is assumed fixed: a flight's arrival is delayed by exactly the same number of minutes as its departure (no en-route recovery/compression mechanism exists in this formulation).
- No crew, passenger, maintenance, ferry-flight, or airport-curfew constraints are modeled; only aircraft-type compatibility, turnaround time, and the scenario-weighted cost objective.
- ML predictions (delay_probability=0.30, cancellation_probability=0.02 for every flight) are illustrative placeholders, not real DisruptionPredictor model output.
- This experiment varies L_i UNIFORMLY across all 16 flights per case (not per-flight); the production default is a uniform 60 minutes for every flight already, so this preserves that structure while sweeping its value.
