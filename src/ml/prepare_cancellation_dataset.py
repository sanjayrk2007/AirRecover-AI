
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_PATH = (
    ROOT
    / "data/processed/historical/staging_q1_q3/aa_flights_2025_q1_q3.csv"
)

OUTPUT_DIR = ROOT / "data/processed/ml/modeling"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Reuse the existing historical feature pipeline.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.build_historical_features import (
    prepare_historical_data,
    build_all_historical_features,
)

KEYS = [
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
]

HISTORICAL_FEATURES = [
    "origin_flights_7d",
    "origin_delay_rate_7d",
    "origin_avg_dep_delay_7d",
    "origin_flights_28d",
    "origin_delay_rate_28d",
    "origin_avg_dep_delay_28d",
    "route_flights_7d",
    "route_delay_rate_7d",
    "route_avg_dep_delay_7d",
    "route_flights_28d",
    "route_delay_rate_28d",
    "route_avg_dep_delay_28d",
]

MODEL_FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dep_hour_sin",
    "dep_hour_cos",
    "arr_hour_sin",
    "arr_hour_cos",
    "Origin",
    "Dest",
    "scheduled_duration",
    "distance",
] + HISTORICAL_FEATURES


def parse_hhmm(series):
    values = pd.to_numeric(series, errors="coerce")

    hours = np.floor(values / 100)
    minutes = values % 100

    valid = (
        values.notna()
        & (hours >= 0)
        & (hours <= 24)
        & (minutes >= 0)
        & (minutes < 60)
        & ~((hours == 24) & (minutes != 0))
    )

    decimal_time = hours + minutes / 60
    decimal_time = decimal_time.where(decimal_time != 24, 0)

    return decimal_time.where(valid)


def normalize_keys(df):
    df = df.copy()

    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"], errors="coerce"
    ).dt.normalize()

    for column in [
        "Flight_Number_Reporting_Airline",
        "CRSDepTime",
    ]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        ).astype("Int64")

    for column in [
        "Reporting_Airline",
        "Origin",
        "Dest",
    ]:
        df[column] = df[column].astype("string").str.strip()

    return df


def build_schedule_features(df):
    df = df.copy()

    dates = pd.to_datetime(df["FlightDate"], errors="coerce")

    df["day_of_week"] = dates.dt.day_of_week
    df["day_of_month"] = dates.dt.day
    df["month"] = dates.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    dep_time = parse_hhmm(df["CRSDepTime"])
    arr_time = parse_hhmm(df["CRSArrTime"])

    df["dep_hour_sin"] = np.sin(2 * np.pi * dep_time / 24)
    df["dep_hour_cos"] = np.cos(2 * np.pi * dep_time / 24)

    df["arr_hour_sin"] = np.sin(2 * np.pi * arr_time / 24)
    df["arr_hour_cos"] = np.cos(2 * np.pi * arr_time / 24)

    df["scheduled_duration"] = pd.to_numeric(
        df["CRSElapsedTime"], errors="coerce"
    )

    df["distance"] = pd.to_numeric(
        df["Distance"], errors="coerce"
    )

    return df


def main():
    print("=" * 65)
    print("AIRRECOVER AI — CANCELLATION DATASET PREPARATION")
    print("=" * 65)

    # Load ALL scheduled flights, including cancelled flights.
    all_flights = pd.read_csv(HISTORICAL_PATH)

    all_flights = normalize_keys(all_flights)

    all_flights["Cancelled"] = pd.to_numeric(
        all_flights["Cancelled"], errors="coerce"
    )

    if all_flights["Cancelled"].isna().any():
        raise ValueError("Missing cancellation labels found.")

    if not all_flights["Cancelled"].isin([0, 1]).all():
        raise ValueError("Cancellation target must contain only 0 and 1.")

    if all_flights[KEYS].isna().any().any():
        raise ValueError("Missing flight identity keys found.")

    if all_flights.duplicated(subset=KEYS).any():
        raise ValueError("Duplicate flight identity keys found.")

    print(f"\nAll scheduled flights: {len(all_flights):,}")
    print(f"Cancelled flights: {int(all_flights['Cancelled'].sum()):,}")

    # Build historical statistics from completed operated flights only.
    historical = prepare_historical_data()

    airport_features, route_features = (
        build_all_historical_features(historical)
    )

    # Generate pre-departure schedule features for every flight.
    dataset = build_schedule_features(all_flights)
    dataset["FlightDate"] = pd.to_datetime(
        dataset["FlightDate"], errors="coerce"
    ).dt.normalize()

    # Merge airport history.
    dataset = dataset.merge(
        airport_features,
        on=["Origin", "FlightDate"],
        how="left",
        validate="many_to_one",
    )

    # Merge route history.
    dataset = dataset.merge(
        route_features,
        on=["Origin", "Dest", "FlightDate"],
        how="left",
        validate="many_to_one",
    )

    if len(dataset) != len(all_flights):
        raise ValueError("Row count changed during feature merging.")

    # No history means zero prior flights.
    # Rates and average delays remain NaN when no history exists.
    count_columns = [
        "origin_flights_7d",
        "origin_flights_28d",
        "route_flights_7d",
        "route_flights_28d",
    ]

    dataset[count_columns] = dataset[count_columns].fillna(0)

    required_features = [
        "dep_hour_sin",
        "dep_hour_cos",
        "arr_hour_sin",
        "arr_hour_cos",
        "scheduled_duration",
        "distance",
    ]

    before = len(dataset)

    dataset = dataset.dropna(
        subset=KEYS + required_features + ["Cancelled"]
    ).copy()

    print(f"\nRows removed for invalid schedule data: {before - len(dataset):,}")

    # Remove duplicate columns introduced by historical feature merges
    dataset = dataset.drop(columns=["Origin.1", "Dest.1"], errors="ignore")

    # Separate quarters using the flight date.
    dates = pd.to_datetime(dataset["FlightDate"])

    quarter_masks = {
        "q1": dates.dt.month.isin([1, 2, 3]),
        "q2": dates.dt.month.isin([4, 5, 6]),
        "q3": dates.dt.month.isin([7, 8, 9]),
    }

    for quarter, mask in quarter_masks.items():
        quarter_df = dataset.loc[mask].copy()

        output = quarter_df[
            KEYS + MODEL_FEATURES + ["Cancelled"]
        ].copy()

        output_path = (
            OUTPUT_DIR
            / f"cancellation_{quarter}_2025.csv"
        )

        output.to_csv(output_path, index=False)

        cancellations = int(output["Cancelled"].sum())

        print("\n" + "-" * 55)
        print(quarter.upper())
        print(f"Records: {len(output):,}")
        print(f"Cancelled: {cancellations:,}")
        print(
            f"Cancellation rate: "
            f"{output['Cancelled'].mean() * 100:.3f}%"
        )
        print(f"Saved: {output_path}")

    print("\nCancellation dataset preparation completed.")


if __name__ == "__main__":
    main()
