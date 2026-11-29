# AirRecover AI — Historical Data Audit

**Project:** AirRecover AI  
**Module:** Level 2 — Data Engineering and Preparation  
**Dataset:** BTS Reporting Carrier On-Time Performance (1987-present)  
**Target Airline:** American Airlines (AA)  
**Observation Period:** January–September 2025 (Q1–Q3)  
**Audit Status:** Historical data audit and feature-readiness review completed  
**Last Updated:** November 29, 2026

---

## 1. Objective

The objective of this audit is to assess the quality, distribution, completeness, and machine-learning readiness of the historical flight dataset used in AirRecover AI.

The audit focuses on identifying:

- Data quality issues and missing values.
- Departure-delay distribution characteristics.
- Class imbalance in the prediction target.
- Potential sources of data leakage.
- Availability of aircraft identifiers for future aircraft-rotation analysis.
- Readiness of historical airport- and route-level features.

These findings guide preprocessing, feature engineering, model selection, and evaluation. Historical BTS data will support ML development and operational analysis, while the optimization environment will use a separate, explicitly labelled synthetic airline network.

## 2. Dataset Overview

### 2.1 Data Source

The historical dataset was obtained from the US Bureau of Transportation Statistics (BTS).

Source: https://www.transtats.bts.gov/

Dataset: Reporting Carrier On-Time Performance (1987-present).

Nine monthly datasets covering January through September 2025 were downloaded.

### 2.2 Extraction and Filtering

The original monthly ZIP archives were processed using Python, Pandas, and ZIP-file utilities.

Records were filtered using:

`Reporting_Airline == "AA"`

A standardized set of 32 columns relevant to flight operations, delay prediction, and future operational analysis was retained.

The data represents reportable US carrier operations and should not be interpreted as a complete record of every American Airlines flight worldwide.

### 2.3 Dataset Summary

| Metric | Value |
|---|---:|
| Total records | 729,485 |
| Selected columns | 32 |
| Observation period | Q1–Q3 2025 |
| Unique origin/destination airports | 132 |
| Unique aircraft tail numbers | 998 |
| Cancelled flights | 15,060 |
| Diverted flights | 2,659 |
| Combined CSV file size | Approximately 102.34 MB |
| Potential duplicate records | 0 |

The duplicate check used the following combination of fields:

`FlightDate, Reporting_Airline, Flight_Number_Reporting_Airline, Origin, Dest, CRSDepTime`

No potential duplicates were identified using this key.

This does not establish universal uniqueness across every possible definition of a flight record.

### 2.4 Quarterly and Monthly Flight Volume

| Period | Records |
|---|---:|
| Q1 2025 | 227,500 |
| Q2 2025 | 253,803 |
| Q3 2025 | 248,182 |
| **Total** | **729,485** |

| Month | Records |
|---|---:|
| January 2025 | 75,088 |
| February 2025 | 69,876 |
| March 2025 | 82,536 |
| April 2025 | 82,261 |
| May 2025 | 86,123 |
| June 2025 | 85,419 |
| July 2025 | 87,852 |
| August 2025 | 83,024 |
| September 2025 | 77,306 |
| **Total** | **729,485** |

The quarterly date ranges were validated:

- Q1: January 1–March 31, 2025.
- Q2: April 1–June 30, 2025.
- Q3: July 1–September 30, 2025.

The combined dataset contains 132 unique origin/destination airports and 998 unique aircraft tail numbers. No missing tail numbers or missing essential identifiers were found in the extracted dataset.

---

## 3. Data Quality Assessment

### 3.1 Missing Values

The initial Q1 audit identified missing values in several columns.

| Column | Missing Records in Q1 |
|---|---:|
| CancellationCode | 222,518 |
| LateAircraftDelay | 180,762 |
| SecurityDelay | 180,762 |
| NASDelay | 180,762 |
| WeatherDelay | 180,762 |
| CarrierDelay | 180,762 |
| ArrDel15 | 5,567 |
| AirTime | 5,567 |
| ActualElapsedTime | 5,567 |
| ArrDelayMinutes | 5,567 |
| ArrDelay | 5,567 |
| ArrTime | 4,999 |
| TaxiIn | 4,999 |
| WheelsOn | 4,999 |
| WheelsOff | 4,971 |
| TaxiOut | 4,971 |
| DepDelay | 4,859 |
| DepDel15 | 4,859 |
| DepDelayMinutes | 4,859 |
| DepTime | 4,859 |

The table above records the original Q1 missing-value audit; these counts should not be treated as Q1–Q3 totals.

**Observations:**

- Missing actual operational timestamps may be associated with cancelled flights or unavailable operational records.
- Delay-cause fields contain substantial missingness and require investigation before use.
- Missing values in prediction labels must not automatically be interpreted as on-time flights.
- Cancellation codes are not applicable to most non-cancelled flights.
- The Q1–Q3 validation found no missing essential identifiers and no missing aircraft tail numbers.

**Decision:**

Missing values will not be indiscriminately replaced with zero. Their meaning and relationship with flight outcomes must first be investigated. Missing historical statistics will be preserved as `NaN` until handled by the ML preprocessing pipeline.

### 3.2 Cancellation and Diversion

| Period | Cancelled Flights | Diverted Flights |
|---|---:|---:|
| Q1 2025 | 4,982 | 585 |
| Q2 2025 | 4,583 | 884 |
| Q3 2025 | 5,495 | 1,190 |
| **Total** | **15,060** | **2,659** |

Cancellations and diversions represent distinct operational outcomes.

They are preserved as separate indicators for disruption analysis rather than being merged into the departure-delay target. Cancelled flights are excluded from the initial departure-delay classifier, while diverted flights are retained when their departure-delay labels are valid.

### 3.3 Aircraft Identifier Availability

The combined Q1–Q3 dataset contains 998 unique aircraft tail numbers, with no missing tail numbers in the extracted records.

This is useful for potential reconstruction of historical aircraft rotations.

However, tail-number availability alone does not establish that every aircraft rotation can be reconstructed reliably.

Further investigation is required to account for:

- Flight sequence and chronological ordering.
- Aircraft arrival and subsequent departure locations.
- Actual versus scheduled timestamps.
- Overnight operations and date transitions.
- Minimum turnaround requirements.
- Missing or inconsistent operational records.

Tail numbers are retained for future aircraft-rotation analysis but are not used in the current baseline classifier.

---

## 4. Departure Delay Distribution Analysis

Departure delays were examined using descriptive statistics and percentile analysis across the combined Q1–Q3 historical dataset.

### 4.1 Descriptive Statistics

| Statistic | Departure Delay |
|---|---:|
| Mean | 19.66 minutes |
| Standard deviation | 79.88 minutes |
| Minimum | -34 minutes |
| 90th percentile | 61 minutes |
| 95th percentile | 110 minutes |
| 99th percentile | 291 minutes |
| 99.9th percentile | 1,089 minutes |
| Maximum | 4,352 minutes |

Negative delay values indicate departures earlier than their scheduled departure times.

### 4.2 Identified Issue: Right-Skewed Distribution

The departure-delay distribution is strongly right-skewed. The mean is substantially influenced by a relatively small number of flights with very long delays.

The high percentiles and maximum value indicate that severe disruption events are present in the historical data.

### 4.3 Extreme Delay Records

The combined Q1–Q3 data contains:

| Delay Threshold | Number of Records |
|---|---:|
| Greater than 180 minutes | 16,638 |
| Greater than 360 minutes | 5,103 |
| Greater than 720 minutes | 1,834 |
| Greater than 1,440 minutes | 304 |

These records require investigation because extremely large delay values may reflect overnight schedule changes, operational reporting conventions, or unusual disruptions.

They must not automatically be classified as erroneous or deleted.

**Decision:**

- Preserve extreme delay records initially.
- Investigate unusually large values and their associated flight records.
- Assess model performance on severe-delay cases separately.
- Consider transformations or robust modelling techniques if justified by experimentation.

---

## 5. Prediction Target and Class Imbalance

### 5.1 Selected Target

The initial prediction target is:

`DepDel15`

This BTS indicator represents whether a flight departed at least 15 minutes later than its scheduled departure time.

- `0`: Departure delay below 15 minutes.
- `1`: Departure delay of 15 minutes or more.
- Missing: Target label unavailable.

### 5.2 Raw Historical Class Distribution

| Period | Class 0 | Class 1 | Missing Labels | Delayed Share Among Known Labels |
|---|---:|---:|---:|---:|
| Q1 2025 | 178,247 | 44,394 | 4,859 | 19.94% |
| Q2 2025 | 183,171 | 66,228 | 4,404 | 26.56% |
| Q3 2025 | 171,973 | 70,951 | 5,258 | 29.21% |
| **Combined** | **533,391** | **181,573** | **14,521** | **25.40%** |

Missing target labels are not converted to class 0.

### 5.3 Baseline Modeling Cohort

For the initial departure-delay classification dataset:

- Cancelled flights are excluded.
- Records with missing `DepDel15` are excluded.
- Diverted flights are retained when their departure-delay labels are valid.

The resulting modeling cohort contains:

| Period | Class 0 | Class 1 | Total Rows | Delayed Share |
|---|---:|---:|---:|---:|
| Q1 2025 | 178,192 | 44,326 | 222,518 | 19.92% |
| Q2 2025 | 183,114 | 66,106 | 249,220 | 26.53% |
| Q3 2025 | 171,912 | 70,775 | 242,687 | 29.16% |
| **Combined** | **533,218** | **181,207** | **714,425** | **25.36%** |

The raw historical label distribution and the cancelled-flight-excluded modeling cohort are different by design.

### 5.4 Why This Matters

The modeling cohort contains approximately four non-delayed flights for every delayed flight.

A naive classifier predicting every flight as class 0 would achieve approximately 74.64% accuracy on the combined modeling cohort without identifying any significantly delayed flights.

Consequently, accuracy alone is insufficient for evaluating the prediction model.

### 5.5 Planned Evaluation Metrics

The following metrics will be considered:

- Precision: Measures how many predicted delayed flights are actually delayed.
- Recall: Measures how many actual delayed flights are detected.
- F1-score: Balances precision and recall.
- ROC-AUC: Measures discrimination across classification thresholds.
- PR-AUC: Evaluates precision-recall performance, particularly useful under class imbalance.

Class weighting and resampling techniques may be explored during experimentation. SMOTE or other resampling methods will only be considered after establishing a baseline and must be applied to training data only.

The delayed-flight proportion increases from Q1 to Q3. This reinforces the need for chronological evaluation; the change should not be attributed to a specific cause without further evidence.

---

## 6. Data Leakage Risk Assessment

### 6.1 Problem Definition

The model is intended to predict whether a flight will experience a departure delay of at least 15 minutes.

Therefore, input features must contain only information available at the intended prediction time.

Using information generated after departure would allow the model to indirectly observe the outcome it is supposed to predict. This creates data leakage and produces misleading evaluation results.

### 6.2 Potentially Suitable Pre-Departure Features

The baseline feature engineering pipeline uses schedule, route, and calendar information.

| Feature | Initial Assessment |
|---|---|
| Origin | Suitable |
| Destination | Suitable |
| Scheduled departure time | Suitable |
| Scheduled arrival time | Suitable |
| Flight date | Suitable; derive calendar features |
| Distance | Suitable |
| Scheduled elapsed time | Suitable |
| Flight number | Excluded from the current baseline |
| Reporting airline | Constant for this dataset; exclude |
| Aircraft tail number | Excluded from the current baseline; requires availability and leakage assessment |

The baseline features include:

- `day_of_week`
- `day_of_month`
- `month`
- `is_weekend`
- `dep_hour_sin`
- `dep_hour_cos`
- `arr_hour_sin`
- `arr_hour_cos`
- `Origin`
- `Dest`
- `scheduled_duration`
- `distance`

`FlightDate` is retained as a date field in the generated dataset, and `DepDel15` is the target.

### 6.3 Features to Exclude from Pre-Departure Prediction

| Feature | Reason |
|---|---|
| DepDelay | Directly related to the prediction target |
| DepDelayMinutes | Directly related to the prediction target |
| DepTime | Actual departure information |
| WheelsOff | Post-departure operational information |
| TaxiOut | Actual operational duration |
| ArrTime | Future operational information |
| ArrDelay | Future outcome |
| ArrDelayMinutes | Future outcome |
| ArrDel15 | Future outcome |
| WheelsOn | Future operational information |
| TaxiIn | Future operational information |
| ActualElapsedTime | Actual flight duration |
| AirTime | Actual flight duration |
| CarrierDelay | Post-operation delay attribution |
| WeatherDelay | Post-operation delay attribution in this dataset |
| NASDelay | Post-operation delay attribution |
| SecurityDelay | Post-operation delay attribution |
| LateAircraftDelay | Post-operation delay attribution |
| CancellationCode | Outcome-related information |
| Cancelled | Separate operational outcome, not a pre-departure predictor |
| Diverted | Post-departure operational outcome |

### 6.4 Historical Feature Availability

Historical airport- and route-level statistics are also used as features.

The advanced feature pipeline generates trailing 7-day and 28-day statistics for:

- Origin airport flight counts, delay rates, and average departure delays.
- Origin-destination route flight counts, delay rates, and average departure delays.

Only completed previous days are included. For a flight on date D, the 7-day window covers D-7 through D-1, and the 28-day window covers D-28 through D-1. The current date is excluded.

Historical delay rates use `DepDelay >= 15`, and historical average delays use `DepDelayMinutes`. Cancelled flights are excluded from these aggregates, while diverted flights are retained.

Missing historical statistics remain `NaN` when no eligible prior observations are available.

### 6.5 Validation Strategy

To reduce temporal leakage:

- Use chronological training, validation, and test partitions.
- Avoid randomly mixing future records into training data.
- Fit preprocessing transformations only on training data.
- Ensure target-derived and post-event features are excluded.
- Ensure historical aggregates use only strictly prior-day information.
- Investigate whether every feature would genuinely be available at the intended prediction time.

The exact prediction cutoff must be defined before finalizing the feature set.

---

## 7. Summary of Identified Challenges

| Challenge | Observation | Planned Response |
|---|---|---|
| Right-skewed distribution | Extreme delay values influence the mean | Investigate outliers; evaluate robust approaches |
| Class imbalance | Approximately 75:25 class distribution in the modeling cohort | Establish a baseline and use suitable metrics |
| Data leakage | Several fields contain post-departure information | Strict feature availability assessment |
| Missing values | Missing labels and operational fields | Investigate missingness before treatment |
| Extreme delays | Maximum recorded delay of 4,352 minutes | Inspect and validate extreme records |
| Aircraft rotation reconstruction | 998 unique tail numbers | Validate chronological aircraft movements |
| Historical feature availability | Early records may lack prior history | Preserve missing values and handle them in training-only preprocessing |
| Temporal leakage | Historical features must not include same-day or future outcomes | Use strict prior-day windows and automated verification |

---

## 8. Current Engineering Decisions

Based on the Q1–Q3 audit and feature-engineering work, the following decisions have been established:

1. Use the Q1–Q3 2025 American Airlines historical dataset for initial ML development.
2. Preserve the original monthly archives unchanged.
3. Keep raw historical data separate from processed ML features.
4. Preserve cancellation and diversion records in the historical source dataset.
5. Exclude cancelled flights from the initial departure-delay classifier.
6. Retain diverted flights when their departure-delay labels are valid.
7. Retain aircraft tail numbers for future rotation reconstruction, but exclude them from the current baseline.
8. Do not automatically remove or clip extreme delays.
9. Do not convert missing target labels into class 0.
10. Use `DepDel15` as the initial departure-delay classification target.
11. Avoid using actual operational fields as pre-departure predictors.
12. Use schedule, route, and calendar information for the baseline feature set.
13. Use strictly prior-day airport and route statistics for advanced historical features.
14. Preserve missing historical statistics until model preprocessing.
15. Evaluate models using metrics beyond accuracy.
16. Use chronological Q1/Q2/Q3 training, validation, and test partitions.

---

## 9. Next Steps

The historical data acquisition, cleaning, validation, baseline feature engineering, and advanced historical feature engineering stages have been completed.

The next Level 2 tasks focus on building the synthetic operational environment:

- Define a compact synthetic airline network of airports and scheduled flights.
- Generate aircraft and aircraft rotations.
- Define airport capacity and turnaround constraints.
- Generate synthetic passenger connections.
- Generate normal and disrupted operating scenarios.
- Validate identifiers, references, aircraft continuity, turnaround, airport capacities, and connection feasibility.
- Validate the baseline schedule before injecting disruptions.
- Ensure scenario generation is reproducible using fixed random seeds.

The initial ML modeling strategy will use Q1 2025 for training, Q2 2025 for validation, and Q3 2025 for final testing. Q3 must remain untouched during model selection.

---
## 10. Level 2 Completion and Subsequent Work

The historical data acquisition, cleaning, validation, baseline feature engineering, and advanced historical feature engineering stages have been completed.

The historical dataset and engineered features are now used by the Level 3 machine learning pipeline.

The subsequent project stages include:

- Completion of delay classification analysis.
- Cancellation prediction and delay regression.
- Definition of a synthetic airline operational network.
- Generation of aircraft schedules and rotations.
- Definition of airport capacity, turnaround, and passenger-connection constraints.
- Development and evaluation of recovery optimisation.

The synthetic operational environment will remain separate from historical BTS data.

## 11. Important Dataset Limitation

The BTS dataset provides historical flight-operation records for reportable US carrier operations.

It does not provide a complete operational representation of the airline network, including full passenger itineraries, passenger connection requirements, complete aircraft assignment plans, or all turnaround and airport-capacity constraints required by the recovery optimizer.

Tail numbers are available, but complete aircraft rotations still require careful reconstruction and validation.

AirRecover AI will therefore use historical BTS data for ML development and operational analysis, while constructing a separate, explicitly labelled synthetic airline network for aircraft recovery, airport capacity, passenger connections, and disruption optimization.

Synthetic operational information will not be misrepresented as actual BTS data.
