# ML-to-Recovery Demo Report

> Synthetic Level 4 network (generate_synthetic_network.py) scored against a checked-in synthetic feature fixture (tests/fixtures/sample_or_demo_flights.csv). NOT real BTS/AA data. Do not cite these numbers as a real-world performance or savings claim.

## 1. ML Predictions

- **F001**: delay_probability=0.159 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.044, risk_level=LOW
- **F002**: delay_probability=0.338 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.030, risk_level=HIGH
- **F003**: delay_probability=0.513 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.061, risk_level=HIGH
- **F004**: delay_probability=0.136 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.035, risk_level=LOW
- **F005**: delay_probability=0.513 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.028, risk_level=HIGH
- **F006**: delay_probability=0.119 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.021, risk_level=LOW
- **F007**: delay_probability=0.315 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.038, risk_level=HIGH
- **F008**: delay_probability=0.497 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.076, risk_level=HIGH
- **F009**: delay_probability=0.125 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.024, risk_level=LOW
- **F010**: delay_probability=0.515 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.049, risk_level=HIGH
- **F011**: delay_probability=0.159 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.040, risk_level=LOW
- **F012**: delay_probability=0.338 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.049, risk_level=HIGH
- **F013**: delay_probability=0.515 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.018, risk_level=HIGH
- **F014**: delay_probability=0.136 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.019, risk_level=LOW
- **F015**: delay_probability=0.515 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.028, risk_level=HIGH
- **F016**: delay_probability=0.159 (threshold=0.28, source=q1q2_holdout_validated), cancellation_probability=0.013, risk_level=LOW

## 2. Scenario Assumptions

- Quantile table is fallback (not fit to real data): **False**
- Weights sum to 1.0: **True**

| Scenario | Weight | Basis |
|---|---:|---|
| nominal | 0.6608 | No additional disruption beyond already-known initial_delay_minutes. |
| delay_p50 | 0.1516 | Empirical p50 quantile of DepDelayMinutes conditional on predicted delay_probability bucket |
| delay_p75 | 0.0758 | Empirical p75 quantile of DepDelayMinutes conditional on predicted delay_probability bucket |
| delay_p90 | 0.0455 | Empirical p90 quantile of DepDelayMinutes conditional on predicted delay_probability bucket |
| delay_tail | 0.0303 | Empirical p90 quantile of DepDelayMinutes conditional on predicted delay_probability bucket, extrapolated x1.5 beyond p90 (sparse tail data -- documented assumption, not a fresh fit) |
| cancellation_stress | 0.0359 | Threshold-conditioned cancellation stress scenario (NOT a stochastic flight-level cancellation simulation): network weight equals mean predicted cancellation_probability, while flights with predicted cancellation_probability >= 0.05 deterministically receive a 180-min disruption proxy in delay-minutes units so the existing rotation simulator can consume it unchanged. |

## 3. Optimization Decisions

- Deterministic plan (nominal-only): `{'F001': 'initial_disruption_response', 'F002': 'accelerated_ground_handling', 'F009': 'initial_disruption_response', 'F010': 'rapid_turnaround_team', 'F013': 'initial_disruption_response'}`
- ML-informed plan (full scenario set): `{'F001': 'initial_disruption_response', 'F002': 'accelerated_ground_handling', 'F009': 'initial_disruption_response', 'F010': 'rapid_turnaround_team', 'F013': 'initial_disruption_response'}` (originally optimized for scenario: optimized_for_nominal)
- Plans identical: **True**

## 4. Measured Outcomes (simulation only)

| Plan | Expected delay (min) | Cost (INR) |
|---|---:|---:|
| No intervention | 359.75 | 0 |
| Deterministic | 232.44 | 17000 |
| ML-informed | 232.44 | 17000 |

_Numbers above are simulation measurements on a synthetic network, not real-world results._