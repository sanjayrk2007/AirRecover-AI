# Task 6: Scenario Robustness Analysis Report

## 1. Objective
Evaluate whether the AirRecover-AI stochastic MILP recovery decisions remain sensible under changing disruption likelihood (6A), disruption severity (6B), and correlated hub disruptions (6C).

## 2. Methodology & Experimental Design
All three experiments reuse the existing MILP formulation (`src/optimization/milp_model.py`), scenario validation (`src/optimization/scenario_framework.py`), probability-dependent Big-M bounds (`src/optimization/milp_inputs.py`), and common USD evaluator (`src/optimization/common_objective_evaluator.py`).

> **Note on ML Predictions:** The ML predictions used across these experiments are derived from `tests/fixtures/sample_or_demo_flights.csv` via `DisruptionPredictor`. They are **illustrative, fixture-derived predictions**, not operationally validated predictions.

- **6A — Disruption Likelihood:** Scales delay probabilities by `0.5x` (low), `1.0x` (moderate), and `2.0x` (high), capped at `1.0`, while keeping F001 initial delay fixed at `120` minutes, cancellation probabilities unchanged, and scenario severity profiles fixed.
- **6B — Disruption Severity:** Varies F001 initial delay across `120` (moderate), `240` (severe), and `360` (extreme) minutes while keeping ML predictions and scenario probabilities fixed.
- **6C — Correlated Disruptions:** Introduces a synthetic `dfw_weather_event` common-event scenario affecting all 8 DFW-touching flights (`F001`, `F004`, `F005`, `F006`, `F010`, `F011`, `F015`, `F016`) simultaneously with `+90` minutes of added delay. Evaluated at synthetic weather-event probabilities `0.00` (baseline independent), `0.20` (moderate), and `0.40` (high), with baseline scenario weights scaled by `1 - p` so all weights sum to `1.0`. These probabilities are **synthetic and illustrative**, not empirically estimated.

## 3. Results Summary

### 6A — Disruption Likelihood
| Condition | Factor | Status | Objective (USD) | Cancel Cost | Delay Cost | Excess Penalty | Cancelled | Reassigned |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `low` | 0.5 | Optimal | \$1,819.63 | \$0.00 | \$732.76 | \$1,086.87 | 0 | 0 |
| `moderate` | 1.0 | Optimal | \$2,005.17 | \$0.00 | \$796.02 | \$1,209.15 | 0 | 0 |
| `high` | 2.0 | Optimal | \$2,365.82 | \$0.00 | \$918.99 | \$1,446.84 | 0 | 0 |

### 6B — Disruption Severity
| Condition | F001 Delay | Status | Objective (USD) | Cancel Cost | Delay Cost | Excess Penalty | Cancelled | Reassigned |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `moderate_120m` | 120m | Optimal | \$2,005.17 | \$0.00 | \$796.02 | \$1,209.15 | 0 | 0 |
| `severe_240m` | 240m | Optimal | \$2,877.97 | \$2,400.00 | \$190.24 | \$287.72 | 4 | 4 |
| `extreme_360m` | 360m | Optimal | \$2,877.97 | \$2,400.00 | \$190.24 | \$287.72 | 4 | 4 |

### 6C — Correlated DFW Weather Disruption
| Condition | Weather Prob | Status | Objective (USD) | Cancel Cost | Delay Cost | Excess Penalty | Cancelled | Reassigned |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_independent` | 0.00 | Optimal | \$2,005.17 | \$0.00 | \$796.02 | \$1,209.15 | 0 | 0 |
| `dfw_correlated_moderate` | 0.20 | Optimal | \$2,847.34 | \$0.00 | \$1,016.02 | \$1,831.32 | 0 | 0 |
| `dfw_correlated_high` | 0.40 | Optimal | \$3,562.78 | \$2,400.00 | \$486.15 | \$676.63 | 4 | 4 |

## 4. Key Findings & Limitations
- **Findings:**
  1. Under moderate severity (`120m`), increasing delay likelihood (6A) increases expected delay and excess-delay penalties smoothly without triggering cancellations or reassignments.
  2. Under severe/extreme single-flight disruption (`240m`–`360m` in 6B), the MILP switches to a containment regime (cancelling 4 flights and reassigning 4 flights), capping expected cost at \$2,877.97.
  3. Under correlated DFW weather disruption (6C), a 20% common-event probability is absorbed without cancellations, whereas a 40% probability triggers the same 4-cancellation / 4-reassignment containment strategy.
- **Limitations:**
  - Small synthetic network (16 flights, 4 aircraft).
  - Fixture-derived ML predictions and synthetic 6C weather probabilities are illustrative, not empirically calibrated.
  - 6A, 6B, and 6C modify different scenario/input dimensions and should not be compared as though they share identical decision spaces.
