
# AirRecover AI ✈️

**ML-assisted airline disruption prediction and recovery optimisation using Machine Learning and Operations Research.**

AirRecover AI aims to predict flight disruptions and support operational recovery decisions through predictive modelling and optimisation.

## Project Overview

Airline disruptions can propagate across aircraft rotations, airport operations, and passenger connections. AirRecover AI explores a data-driven approach to anticipating disruptions and evaluating recovery strategies.

The project combines:

- Historical airline data engineering and feature construction.
- Machine learning for flight disruption prediction.
- A synthetic operational environment for aircraft and passenger recovery.
- Operations Research methods for disruption recovery optimisation.

## Architecture

```text
Historical BTS Flight Data
          |
          v
Data Cleaning and Validation
          |
          v
Feature Engineering
          |
          +--------------------------+
          |                          |
          v                          v
Delay Prediction              Cancellation Prediction
          |                          |
          +------------+-------------+
                       |
                       v
             Disruption Information
                       |
                       v
          Synthetic Airline Network
                       |
                       v
             Recovery Optimisation
                       |
                       v
          Recovery Decisions and Analysis
```

Historical BTS data supports machine learning and operational analysis. The recovery environment uses a separate, explicitly labelled synthetic airline network because BTS does not provide complete passenger itineraries or all operational constraints required for recovery optimisation.

## Current Implementation Status

| Level | Module | Status |
|---|---|---|
| Level 1 | Project foundation and data acquisition | Completed |
| Level 2 | Historical data engineering and feature preparation | Completed |
| Level 3 | EDA and ML dataset preparation | Completed |
| Level 3 | Advanced delay classification experiments | Completed; further analysis ongoing |
| Level 3 | Delay-probability calibration and threshold selection | Implemented (`build_calibrated_delay_classifier.py`); the calibrated artifact must be built locally — see Reproducibility. Without it, inference falls back to an explicitly labeled unvalidated threshold. |
| Level 3 | Delay-minutes regression | Completed; retains a near-zero Q3 R^2 (~0.003) and is reported for visibility only, never used for risk or OR decisions. |
| Level 3 | Delay-severity scenario alternatives (for OR use) | Implemented (`build_delay_severity_scenarios.py`); evaluates an empirical quantile table and a quantile-regression alternative against the point regression. Requires the artifact to be built locally — see Reproducibility. |
| Level 4 | Synthetic airline operational environment | Completed (small, fully synthetic 4-aircraft/16-flight single-day network; see Limitations). |
| Level 5 | Probabilistic scenario framework + recovery optimisation | Implemented (`src/optimization/`); see "Recovery Optimization" below and `docs/level_4_recovery_optimization_methodology.md` for methodology, and Limitations for scale caveats. |
| Level 6 | Integration, evaluation and deployment | Upcoming |

## Dataset

**Source:** US Bureau of Transportation Statistics (BTS)  
**Dataset:** Reporting Carrier On-Time Performance  
**Carrier:** American Airlines (AA)  
**Observation period:** January–September 2025

| Quarter | Historical flights |
|---|---:|
| Q1 2025 | 227,500 |
| Q2 2025 | 253,803 |
| Q3 2025 | 248,182 |
| **Total** | **729,485** |

The departure-delay classification cohort contains 714,425 operated flights with valid delay labels.

The cancellation dataset retains all 729,485 scheduled flights, including cancelled flights.

## Machine Learning

### Delay Classification

The initial target is `DepDel15`:

- `0`: Departure delay below 15 minutes.
- `1`: Departure delay of at least 15 minutes.

The experiments compare:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- HistGradientBoosting
- XGBoost
- LightGBM
- Multi-Layer Perceptron (MLP)

The chronological evaluation strategy:

- Q1 2025: Training
- Q2 2025: Validation and model selection
- Q1 + Q2 2025: Final candidate training
- Q3 2025: Current test evaluation

### Q2 Validation Results

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Random Forest | 0.4119 | 0.6837 |
| Logistic Regression | 0.4053 | 0.6767 |
| LightGBM | 0.3916 | 0.6670 |
| HistGradientBoosting | 0.3859 | 0.6663 |
| XGBoost | 0.3855 | 0.6594 |
| Decision Tree | 0.3372 | 0.6106 |
| MLP | 0.3162 | 0.5824 |
| Dummy | 0.2653 | 0.5000 |

### Q3 Current Test Snapshot

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.4720 | 0.7040 | 0.3845 | 0.8120 | 0.5219 |
| LightGBM | 0.4490 | 0.6915 | 0.3846 | 0.7979 | 0.5190 |
| Logistic Regression | 0.4312 | 0.6806 | 0.3543 | 0.8709 | 0.5037 |

These results use the default classification threshold of 0.5. Threshold optimisation and probability calibration have not yet been completed.

Random Forest is currently the leading candidate. LightGBM remains a strong alternative because of its substantially shorter training time.

## Recovery Optimization (ML-to-OR Pipeline)

The recovery layer (`src/optimization/`) turns ML outputs into a
probabilistic set of disruption scenarios and optimizes a recovery action
plan against them, rather than reacting to a single deterministic forecast.

- **Scenario construction** (`scenario_framework.py`): each flight's
  `delay_probability` and `cancellation_probability` are decomposed into
  mutually exclusive on-time / delayed / cancelled outcome probabilities
  that sum to 1. The "delayed" outcome is split into p50/p75/p90(+tail)
  quantile-based scenarios using an empirical conditional quantile table
  (fit by `src/ml/build_delay_severity_scenarios.py`) instead of the weak
  delay-minutes point regression. Cancellation gets its own weighted
  scenario branch rather than being folded into a delay multiplier.
- **Optimization** (`optimize_recovery.py`): an exact Pareto-enumeration
  optimizer generates a candidate plan per scenario; every candidate is
  then evaluated under the full weighted scenario set and the
  lowest-expected-objective candidate is selected.
- **Deterministic vs. ML-informed comparison**
  (`compare_deterministic_vs_ml_plans.py`): scores a plan built only from
  known delays against the ML-informed plan, under identical scenarios,
  budgets, and objective function.
- **Sensitivity analysis** (`sensitivity_analysis.py`): sweeps budget,
  `lambda_cost`, the cancellation threshold/disruption-minutes proxy, and
  the delay-quantile band-mass split, to show how much the recommended
  plan depends on each assumption.
- **Reporting** (`run_ml_to_recovery_demo.py`): produces a report that
  separates ML predictions, scenario assumptions, optimization decisions,
  and measured (simulated) outcomes into distinct sections, so a reader
  never has to guess which kind of statement a number represents.

Full methodology, the scenario-weight derivation, and known limitations are
documented in
[`docs/level_4_recovery_optimization_methodology.md`](docs/level_4_recovery_optimization_methodology.md).

**Important:** the operational network these scripts run against
(`data/synthetic/operations/`) is a small, fully synthetic 4-aircraft /
16-flight / single-day network, and the ML predictions they use are scored
from a checked-in synthetic feature fixture
(`tests/fixtures/sample_or_demo_flights.csv`), not real BTS/AA flights. Every
number these scripts produce is illustrative of the *method*; none of it is
a real-world performance, delay-reduction, or cost-savings claim.

### MILP v1.0 Validation Experiments (`scripts/`)

These are standalone, validation-only scripts (not production modules) run
against the exact MILP model in `src/optimization/milp_model.py`:

- **`validate_aircraft_rotations.py`** — aircraft-rotation and turnaround-feasibility
  validation; read-only with respect to the MILP formulation.
- **`run_controlled_disruption_tests.py`** — compares MILP v1.0 recovery
  behaviour under three controlled disruption conditions.
- **`run_delay_threshold_sensitivity.py`** (Task 3) — sweeps the delay
  threshold and reuses the rotation-validation and controlled-disruption
  scripts above.
- **`benchmark_milp_vs_heuristic.py`** — reproducible benchmark comparing
  MILP v1.0 against the heuristic recovery optimizer (`optimize_recovery.py`).
- **`run_scenario_robustness.py`** (Task 6) — Experiments 6A–6C: disruption
  likelihood, scenario-count, and spatially-correlated-disruption robustness.
- **`run_cost_sensitivity.py`** (Task 7) — Experiments 7A–7C: sweeps
  cancellation cost, delay cost, and excess-delay penalty.
- **`run_scalability_analysis.py`** (Task 8) — scalability analysis across
  network sizes.

Each writes its comparison/plan CSVs and a markdown report to the matching
subdirectory under `reports/level_4/`. Run any of them directly, e.g.
`python -m scripts.run_cost_sensitivity`.

## Repository Structure

```text
AirRecover-AI/
├── data/
│   └── synthetic/operations/   # small, fully synthetic OR demo network (committed)
├── docs/
│   ├── data_dictionary.md
│   ├── historical_data_audit.md
│   ├── level_3_ml_documentation.md
│   └── level_4_recovery_optimization_methodology.md
├── models/                     # several artifacts ARE committed (see note below);
│                                #  build missing ones locally per Reproducibility
├── reports/
│   ├── level_3/
│   │   ├── figures/
│   │   ├── metrics/
│   │   ├── model_comparison/
│   │   ├── calibration/
│   │   └── delay_regression/
│   └── level_4/
│       ├── recovery/
│       └── sensitivity/
├── src/
│   ├── data/
│   ├── ml/
│   └── optimization/           # scenario framework, exact optimizer, comparison,
│                                #  sensitivity analysis, reporting
├── tests/
│   └── fixtures/                # small, checked-in synthetic fixtures for fresh-clone tests
├── requirements.txt
└── README.md
```

Raw and processed datasets and the Python virtual environment are not
committed to Git. Model artifacts are a partial exception: some are
committed (for example `models/delay_classification/best_delay_classifier.joblib`)
so the pipeline is runnable out of the box, while others (the calibrated
classifier, the delay-severity quantile table) must be built locally — see
Reproducibility below for exactly which, and why.

## Setup

Clone the repository:

```bash
git clone https://github.com/sanjayrk2007/AirRecover-AI.git
cd AirRecover-AI
```

Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The MILP model (`src/optimization/milp_model.py`) solves with
[PuLP](https://github.com/coin-or/pulp)'s `COIN_CMD` interface, which
requires the CBC solver binary to be present on the system (PuLP itself
is installed via `requirements.txt`, but CBC is not a Python package).
On Debian/Ubuntu:

```bash
sudo apt-get install coinor-cbc
```

Without it, every MILP-based test and script (`tests/test_milp_constraints.py`,
`scripts/run_cost_sensitivity.py`, etc.) fails with
`RuntimeError: CBC solver (COIN_CMD) is not available in this environment.`

## Reproducibility and Evaluation Notes

- Historical features use strictly prior-day observations.
- Preprocessing is fitted on training data.
- Flight identity fields are retained for dataset construction and auditing, not used as model predictors.
- Cancelled flights are excluded from the departure-delay classifier but retained in the cancellation dataset.
- PR-AUC is used alongside ROC-AUC, precision, recall, and F1.
- Q3 results are reported as the current test snapshot. Q3 will not be used for further threshold or hyperparameter tuning.

### What runs out of the box vs. what you must build locally

The test suite (`pytest`) and every script under `src/optimization/` run
immediately after `pip install -r requirements.txt`, using only checked-in
synthetic fixtures (`tests/fixtures/`, `data/synthetic/operations/`) and the
committed `best_delay_classifier.joblib` / `best_delay_regressor.joblib` /
`best_cancellation_classifier.joblib` artifacts:

```bash
pip install -r requirements.txt
pytest -q
python -m src.optimization.run_ml_to_recovery_demo
python -m src.optimization.compare_deterministic_vs_ml_plans
python -m src.optimization.sensitivity_analysis
```

Two artifacts are **not** committed and the above scripts clearly flag when
they are missing — they fall back to an explicitly labeled
unvalidated/default behavior rather than failing silently:

1. **Calibrated delay classifier.** Without it, `DisruptionPredictor` uses
   the uncalibrated classifier at a provisional 0.50 threshold, and labels
   this as `delay_threshold_source: "provisional_unvalidated"` in every
   prediction. To build it:
   ```bash
   # Requires the full historical data pipeline to have been run first
   # (raw BTS archives -> clean_historical_data.py -> build_historical_features.py
   # -> prepare_ml_datasets.py), producing data/processed/ml/modeling/.
   python -m src.ml.build_calibrated_delay_classifier
   ```
2. **Delay-severity quantile table** (used by the OR scenario framework
   instead of the weak point regression). Without it, `scenario_framework`
   uses an explicitly labeled `FALLBACK_DEFAULT` table (every scenario
   built from it is flagged `quantile_table_is_fallback: true`). To build
   it (also requires the processed data pipeline above):
   ```bash
   python -m src.ml.build_delay_severity_scenarios
   ```

Neither fallback is silently treated as validated anywhere in this
pipeline — every prediction, scenario, and report surfaces its own
provenance flag.

## Documentation

- [Historical Data Dictionary](docs/data_dictionary.md)
- [Historical Data Audit](docs/historical_data_audit.md)
- [Level 3 ML Documentation](docs/level_3_ml_documentation.md)
- [Level 4 Recovery Optimization Methodology](docs/level_4_recovery_optimization_methodology.md)
- [EDA Report](reports/level_3/eda_report.md)

## Limitations

- The delay-minutes point regression has a Q3 retrospective R^2 of
  approximately 0.003 and is reported for visibility only; it is never
  used to derive risk levels or OR scenario magnitudes.
- The synthetic operational network used by the recovery-optimization
  scripts is a single-day, 4-aircraft, 16-flight toy network. It exercises
  the ML-to-OR integration end to end but is too small to demonstrate
  recovery decisions at a realistic operational scale.
- The exact recovery optimizer enumerates candidate actions via
  `itertools.product` across per-aircraft Pareto fronts; this does not
  scale to a realistic network size and would need a different
  formulation (e.g. an explicit MILP/CP model or decomposition) before
  being used on anything beyond the current demo network.
- Per-flight outcome probabilities in the scenario framework are averaged
  into one network-wide weight per scenario, which does not model
  correlation between individual flights' disruptions (see
  `docs/level_4_recovery_optimization_methodology.md` Section 8 for the
  full list of recorded limitations).
- No script in this repository currently evaluates the recovery
  optimizer against real BTS-derived predictions end to end; doing so
  requires running the full historical data pipeline locally (raw BTS
  archives are not committed). All recovery-optimization numbers reported
  by this repository are illustrative of the method on synthetic data, not
  a real-world performance or savings claim.

## Disclaimer

This is an educational and engineering project. Historical BTS records are not a complete representation of every American Airlines operation worldwide. The synthetic recovery environment will be clearly distinguished from historical operational data.
