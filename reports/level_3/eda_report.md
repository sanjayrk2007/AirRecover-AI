# AirRecover AI — Level 3 EDA Report

## Dataset overview

- **advanced_records:** 714,425
- **historical_records:** 729,485
- **delay_target_known:** 714,425
- **delay_class_0:** 533,218
- **delay_class_1:** 181,207
- **delay_rate_percent:** 25.364
- **cancellation_records_known:** 729,485
- **cancellations:** 15,060
- **cancellation_rate_percent:** 2.064
- **delay_median_minutes:** 0.0
- **delay_p90_minutes:** 61.0
- **delay_p95_minutes:** 110.0
- **delay_p99_minutes:** 291.0

## Missing values

| Feature | Missing count | Missing % |
|---|---:|---:|
| FlightDate | 0 | 0.000% |
| day_of_week | 0 | 0.000% |
| day_of_month | 0 | 0.000% |
| month | 0 | 0.000% |
| is_weekend | 0 | 0.000% |
| dep_hour_sin | 0 | 0.000% |
| dep_hour_cos | 0 | 0.000% |
| arr_hour_sin | 0 | 0.000% |
| arr_hour_cos | 0 | 0.000% |
| Origin | 0 | 0.000% |
| Dest | 0 | 0.000% |
| scheduled_duration | 0 | 0.000% |
| distance | 0 | 0.000% |
| DepDel15 | 0 | 0.000% |
| origin_flights_7d | 2,407 | 0.337% |
| origin_delay_rate_7d | 2,449 | 0.343% |
| origin_avg_dep_delay_7d | 2,449 | 0.343% |
| origin_flights_28d | 2,407 | 0.337% |
| origin_delay_rate_28d | 2,446 | 0.342% |
| origin_avg_dep_delay_28d | 2,446 | 0.342% |
| route_flights_7d | 2,407 | 0.337% |
| route_delay_rate_7d | 3,030 | 0.424% |
| route_avg_dep_delay_7d | 3,030 | 0.424% |
| route_flights_28d | 2,407 | 0.337% |
| route_delay_rate_28d | 3,000 | 0.420% |
| route_avg_dep_delay_28d | 3,000 | 0.420% |

## Cancellation label availability

Cancellation analysis uses the historical staging dataset, not the advanced delay-classification dataset. This preserves cancelled flights as valid cancellation target observations.

## Important limitations

- These are historical BTS observations, not live airline data.
- Q3 is not yet being treated as a model test set in this EDA.
- Correlation does not establish predictive importance.
- Extreme delays are visualized with a 99th-percentile display cutoff; source observations are not deleted.
- Historical aggregates must be checked against the intended prediction-time cutoff before model training.