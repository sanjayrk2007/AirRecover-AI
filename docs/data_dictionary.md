
# AirRecover AI — Historical Data Dictionary

**Dataset:** American Airlines (AA), BTS Q1 2025  
**Source:** Bureau of Transportation Statistics  
**Records:** 227,500  
**Columns:** 32

## 1. Purpose

This document defines the fields extracted from the BTS historical flight dataset.

It describes their meaning, data types, potential use in machine learning, and relevance to airline disruption recovery.

Feature suitability is assessed for a pre-departure prediction task. Actual suitability will depend on the prediction cutoff and operational availability.

## 2. Flight Identification and Scheduling

| Column | Data Type | Description | ML Suitability | OR Relevance |
|---|---|---|---|---|
| FlightDate | str | Scheduled flight operating date | Yes; derive calendar features | High |
| Reporting_Airline | str | Reporting carrier code (AA) | No; constant in this dataset | High |
| Tail_Number | str | Aircraft registration identifier | Conditional; investigate leakage | Very high |
| Flight_Number_Reporting_Airline | int64 | Flight number reported by the carrier | Candidate feature | High |
| Origin | str | Origin airport code | Yes | Very high |
| Dest | str | Destination airport code | Yes | Very high |
| CRSDepTime | int64 | Scheduled departure time | Yes | Very high |
| CRSArrTime | int64 | Scheduled arrival time | Yes | High |
| CRSElapsedTime | float64 | Scheduled elapsed flight time in minutes | Yes | High |
| Distance | float64 | Flight distance in miles | Yes | High |

## 3. Actual Departure Information

| Column | Data Type | Description | ML Suitability | OR Relevance |
|---|---|---|---|---|
| DepTime | float64 | Actual departure time | Exclude: post-event | High for historical analysis |
| DepDelay | float64 | Departure delay in minutes | Exclude: target-derived | High for evaluation |
| DepDelayMinutes | float64 | Non-negative departure delay duration in minutes | Exclude: target-derived | High for evaluation |
| DepDel15 | float64 | Indicator for departure delay of at least 15 minutes | Prediction target | High |
| TaxiOut | float64 | Taxi-out duration in minutes | Exclude: post-event | High for operational analysis |
| WheelsOff | float64 | Actual wheels-off time | Exclude: post-event | High for historical analysis |

## 4. Actual Arrival Information

| Column | Data Type | Description | ML Suitability | OR Relevance |
|---|---|---|---|---|
| WheelsOn | float64 | Actual wheels-on time | Exclude: future information | High |
| TaxiIn | float64 | Taxi-in duration in minutes | Exclude: future information | High |
| ArrTime | float64 | Actual arrival time | Exclude: future information | High |
| ArrDelay | float64 | Arrival delay in minutes | Exclude: future information | High |
| ArrDelayMinutes | float64 | Non-negative arrival delay duration in minutes | Exclude: future information | High |
| ArrDel15 | float64 | Indicator for arrival delay of at least 15 minutes | Exclude: future outcome | High |
| ActualElapsedTime | float64 | Actual elapsed flight time in minutes | Exclude: future information | High |
| AirTime | float64 | Time spent in the air, in minutes | Exclude: future information | High |

## 5. Cancellation and Diversion

| Column | Data Type | Description | ML Suitability | OR Relevance |
|---|---|---|---|---|
| Cancelled | float64 | Indicates whether the flight was cancelled | Separate prediction target or outcome | Very high |
| CancellationCode | float64 | Cancellation reason code | Exclude: outcome information | High for analysis |
| Diverted | float64 | Indicates whether the flight was diverted | Separate outcome | High |

## 6. Delay Cause Information

| Column | Data Type | Description | ML Suitability | OR Relevance |
|---|---|---|---|---|
| CarrierDelay | float64 | Delay minutes attributed to carrier-related causes | Exclude: post-operation information | High for analysis |
| WeatherDelay | float64 | Delay minutes attributed to weather | Exclude: post-operation information | High for analysis |
| NASDelay | float64 | Delay minutes attributed to the National Aviation System | Exclude: post-operation information | High for analysis |
| SecurityDelay | float64 | Delay minutes attributed to security-related causes | Exclude: post-operation information | High for analysis |
| LateAircraftDelay | float64 | Delay minutes attributed to a late-arriving aircraft | Exclude: post-operation information | Very high for analysis |

## 7. Feature Readiness Classification

### 7.1 Potential Pre-Departure Predictors

- FlightDate and derived calendar features
- Origin
- Dest
- CRSDepTime
- CRSArrTime
- CRSElapsedTime
- Distance
- Flight_Number_Reporting_Airline (subject to generalization testing)

### 7.2 Conditional Features

- Tail_Number: potentially useful for aircraft-history and rotation features, provided aircraft assignment is known at prediction time and historical information is constructed without leakage.
- Reporting_Airline: constant in the current AA-only dataset, so it offers no predictive variation.

### 7.3 Target

- DepDel15: initial binary classification target.

### 7.4 Excluded from Pre-Departure Prediction

Actual departure and arrival times, actual delay measurements, taxi durations, wheels-off/wheels-on timestamps, cancellation codes, delay-cause fields, and other post-event information.

These fields remain valuable for historical analysis, evaluation, and future optimization.

## 8. Important Notes

1. Pandas represents several indicator columns as float64 because missing values are present.
2. Missing values must not automatically be converted to zero.
3. The BTS dataset records historical operations; it does not guarantee that every field was available to an airline at a particular prediction cutoff.
4. OR relevance indicates potential usefulness, not automatic inclusion in the optimization model.
5. Feature selection must be finalized after assessing operational availability and leakage risk.

## 9. Next Steps

- Calculate missing-value percentages for all 32 columns.
- Investigate missing target labels.
- Validate extreme delay records.
- Assess aircraft tail-number reliability.
- Finalize the leakage-safe ML feature set.
