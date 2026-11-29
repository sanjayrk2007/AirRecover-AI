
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
| Level 3 | Threshold analysis and delay regression | Upcoming |
| Level 4 | Synthetic airline operational environment | Upcoming |
| Level 5 | Recovery optimisation | Upcoming |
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

## Repository Structure

```text
AirRecover-AI/
├── data/
├── docs/
│   ├── data_dictionary.md
│   ├── historical_data_audit.md
│   └── level_3_ml_documentation.md
├── reports/
│   └── level_3/
│       ├── figures/
│       ├── metrics/
│       └── model_comparison/
├── src/
│   ├── data/
│   └── ml/
├── tests/
├── requirements.txt
└── README.md
```

Raw and processed datasets, the Python virtual environment, and generated model binaries are not intended to be committed to Git.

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

## Reproducibility and Evaluation Notes

- Historical features use strictly prior-day observations.
- Preprocessing is fitted on training data.
- Flight identity fields are retained for dataset construction and auditing, not used as model predictors.
- Cancelled flights are excluded from the departure-delay classifier but retained in the cancellation dataset.
- PR-AUC is used alongside ROC-AUC, precision, recall, and F1.
- Q3 results are reported as the current test snapshot. Q3 will not be used for further threshold or hyperparameter tuning.

## Documentation

- [Historical Data Dictionary](docs/data_dictionary.md)
- [Historical Data Audit](docs/historical_data_audit.md)
- [Level 3 ML Documentation](docs/level_3_ml_documentation.md)
- [EDA Report](reports/level_3/eda_report.md)

## Disclaimer

This is an educational and engineering project. Historical BTS records are not a complete representation of every American Airlines operation worldwide. The synthetic recovery environment will be clearly distinguished from historical operational data.
