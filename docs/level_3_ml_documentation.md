
# AirRecover AI — Level 3: Machine Learning

**Module:** Exploratory Data Analysis, ML Dataset Preparation and Predictive Modelling  
**Historical data:** American Airlines (AA), BTS, Q1–Q3 2025  
**Status:** EDA, dataset preparation and initial advanced delay classification completed  
**Last updated:** November 29, 2026

---

## 1. Objective

Level 3 develops the predictive machine learning component of AirRecover AI.

The initial modelling tasks are:

1. Departure-delay classification.
2. Cancellation classification.
3. Departure-delay regression.

The completed work currently includes EDA, modelling dataset preparation, cancellation dataset preparation and advanced departure-delay classification experiments.

Cancellation modelling and delay regression remain upcoming tasks.

## 2. Modelling Datasets

Two separate cohorts are constructed because departure-delay and cancellation prediction have different data requirements.

### 2.1 Departure-delay classification

Cancelled flights and records with missing `DepDel15` are excluded. Diverted flights are retained when their departure-delay labels are valid.

| Quarter | Class 0 | Class 1 | Total | Delay rate |
|---|---:|---:|---:|---:|
| Q1 2025 | 178,192 | 44,326 | 222,518 | 19.92% |
| Q2 2025 | 183,114 | 66,106 | 249,220 | 26.53% |
| Q3 2025 | 171,912 | 70,775 | 242,687 | 29.16% |
| **Total** | **533,218** | **181,207** | **714,425** | **25.36%** |

### 2.2 Cancellation classification

All scheduled flights are retained, including cancelled flights.

| Quarter | Scheduled flights | Cancelled flights | Cancellation rate |
|---|---:|---:|---:|
| Q1 2025 | 227,500 | 4,982 | 2.190% |
| Q2 2025 | 253,803 | 4,583 | 1.806% |
| Q3 2025 | 248,182 | 5,495 | 2.214% |
| **Total** | **729,485** | **15,060** | **2.064%** |

## 3. Exploratory Data Analysis

EDA examines:

- Delay class distribution.
- Departure-delay severity.
- Monthly delay rates.
- Monthly cancellation rates.
- Missing values.
- Feature correlations.

Important findings:

- The departure-delay cohort contains approximately 25.36% positive labels.
- The delay rate increases from 19.92% in Q1 to 29.16% in Q3.
- The median departure delay is zero minutes.
- The 90th, 95th and 99th percentiles are 61, 110 and 291 minutes.
- Scheduled duration and distance are highly correlated.
- Historical airport and route features also contain correlated variables.

Generated figures and the EDA summary are stored under `reports/level_3/`.

## 4. Feature Engineering

### 4.1 Schedule and calendar features

- `day_of_week`
- `day_of_month`
- `month`
- `is_weekend`
- `dep_hour_sin`
- `dep_hour_cos`
- `arr_hour_sin`
- `arr_hour_cos`
- `scheduled_duration`
- `distance`
- `Origin`
- `Dest`

Cyclical encoding represents the repeating nature of departure and arrival times.

### 4.2 Historical airport and route features

Trailing 7-day and 28-day statistics are generated for origin airports and origin-destination routes.

For a flight on date D:

- 7-day history: D-7 through D-1.
- 28-day history: D-28 through D-1.

The current day is excluded.

Features include historical flight counts, delay rates and average departure delays.

Cancelled flights are excluded from these historical aggregates. Missing historical statistics are preserved as NaN and handled during model preprocessing.

### 4.3 Flight identity versus predictors

Flight identity fields are retained for exact target matching and auditing:

- `FlightDate`
- `Reporting_Airline`
- `Flight_Number_Reporting_Airline`
- `Origin`
- `Dest`
- `CRSDepTime`

They are not all used as model predictors.

The classifier excludes `FlightDate`, `Reporting_Airline`, `Flight_Number_Reporting_Airline` and `CRSDepTime`. `Origin` and `Dest` are used as categorical predictors.

Actual operational outcomes and post-event fields are excluded.

## 5. Temporal Evaluation and Leakage Prevention

The evaluation strategy is chronological:

| Dataset | Role |
|---|---|
| Q1 2025 | Initial training |
| Q2 2025 | Validation and model selection |
| Q1 + Q2 2025 | Final candidate training |
| Q3 2025 | Current test evaluation |

Preprocessing is fitted on training data only. Historical features use strictly prior-day observations.

**Test-set qualification:** Q3 results have now been inspected and reported. Q3 is therefore the current test snapshot, not an untouched holdout for future tuning. Threshold selection and hyperparameter tuning must use Q2.

## 6. Delay Classification Experiments

The target is `DepDel15`:

- `0`: Departure delay below 15 minutes.
- `1`: Departure delay of at least 15 minutes.

Eight models were evaluated:

1. Dummy Classifier
2. Logistic Regression
3. Decision Tree
4. Random Forest
5. HistGradientBoosting
6. XGBoost
7. LightGBM
8. Multi-Layer Perceptron (MLP)

### 6.1 Q2 validation results

Models were initially trained on Q1 and evaluated on Q2.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.411871 | 0.683743 | 0.354815 | 0.768069 | 0.485397 |
| Logistic Regression | 0.405305 | 0.676741 | 0.321797 | 0.859710 | 0.468304 |
| LightGBM | 0.391586 | 0.666968 | 0.361887 | 0.690588 | 0.474908 |
| HistGradientBoosting | 0.385946 | 0.666281 | 0.472067 | 0.044867 | 0.081946 |
| XGBoost | 0.385514 | 0.659442 | 0.362428 | 0.649291 | 0.465191 |
| Decision Tree | 0.337171 | 0.610603 | 0.325439 | 0.625707 | 0.428177 |
| MLP | 0.316161 | 0.582404 | 0.331711 | 0.153587 | 0.209959 |
| Dummy | 0.265252 | 0.500000 | 0.000000 | 0.000000 | 0.000000 |

The top three candidates by Q2 PR-AUC were Random Forest, Logistic Regression and LightGBM.

### 6.2 Q3 current test snapshot

The three shortlisted candidates were retrained on Q1 + Q2 and evaluated on Q3.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.471951 | 0.704025 | 0.384495 | 0.811968 | 0.521867 |
| LightGBM | 0.448952 | 0.691481 | 0.384619 | 0.797937 | 0.519048 |
| Logistic Regression | 0.431194 | 0.680578 | 0.354346 | 0.870872 | 0.503731 |

These results use the default classification threshold of 0.5.

Random Forest currently leads in PR-AUC and F1. LightGBM provides a strong alternative with substantially shorter training time. Logistic Regression achieves higher recall but lower precision.

### 6.3 Model selection

Random Forest is the current leading candidate based on Q2 validation ranking and the reported Q3 snapshot.

LightGBM remains a strong alternative due to training efficiency and similar threshold-0.5 precision, recall and F1.

The final operating model has not been selected. Operational costs and threshold analysis must inform that decision.

## 7. Evaluation Metrics

- **PR-AUC:** Precision-recall ranking performance, useful for imbalanced targets.
- **ROC-AUC:** Discrimination across classification thresholds.
- **Precision:** Fraction of predicted delayed flights that were actually delayed.
- **Recall:** Fraction of actual delayed flights detected.
- **F1-score:** Harmonic mean of precision and recall.
- **Accuracy:** Overall fraction of correct predictions.

Accuracy alone is insufficient because the target is imbalanced.

Precision, recall and F1 depend on the selected threshold, while PR-AUC and ROC-AUC evaluate ranking performance across thresholds.

## 8. Generated Outputs

### Source scripts

```text
src/ml/
├── eda.py
├── prepare_ml_datasets.py
├── prepare_cancellation_dataset.py
├── train_delay_classifier.py
└── train_delay_classifier_advanced.py
```

### Evaluation reports

```text
reports/level_3/
├── eda_report.md
├── figures/
├── metrics/
└── model_comparison/
```

The reports directory contains EDA figures, summary metrics, model comparison CSVs and the Q3 evaluation summary.

### Trained models

Model pipelines are saved locally under `models/delay_classification/`.

Generated model binaries and datasets are excluded from Git. Training scripts and evaluation reports are retained for reproducibility.

## 9. Limitations

1. BTS covers reportable US carrier operations, not all American Airlines worldwide operations.
2. BTS does not contain complete passenger itineraries or all recovery constraints.
3. The precise operational prediction cutoff still needs to be defined.
4. Threshold optimisation and probability calibration have not been completed.
5. Q3 has already been inspected and cannot be treated as an untouched holdout.
6. Cancellation modelling and delay regression remain upcoming.
7. The MLP experiment is a baseline, not an exhaustive deep-learning investigation.

## 10. Next Steps

### Machine learning

- Analyse classification thresholds using Q2.
- Examine probability calibration.
- Select an operating threshold based on operational trade-offs.
- Train and evaluate departure-delay regression models.
- Train a cancellation classifier using the complete scheduled-flight cohort.

### Recovery optimisation

- Build a synthetic airline operational network.
- Generate aircraft schedules and rotations.
- Define airport capacity, turnaround and passenger-connection constraints.
- Connect predictions to the recovery environment.
- Develop and evaluate recovery optimisation methods.

## 11. Reproducibility Principles

1. Preserve historical source data.
2. Separate cancelled-flight and operated-flight modelling cohorts.
3. Do not convert missing target labels into negative labels.
4. Use strictly prior-day historical features.
5. Keep identity fields separate from model predictors.
6. Fit preprocessing only on training data.
7. Use chronological validation.
8. Select models using validation data, not test data.
9. Report multiple metrics for imbalanced classification.
10. Clearly distinguish historical BTS data from synthetic operational data.
