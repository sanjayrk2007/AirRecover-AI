
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "historical" / "staging_q1_q3"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "ml" / "baseline"
)

QUARTERS = {
    "Q1": "aa_flights_q1_2025.csv",
    "Q2": "aa_flights_q2_2025.csv",
    "Q3": "aa_flights_q3_2025.csv",
}


def parse_hhmm(series):
    """Convert HHMM scheduled times into decimal hours."""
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

    # 2400 represents midnight.
    decimal_time = decimal_time.where(decimal_time != 24, 0)

    return decimal_time.where(valid)


def build_features(quarter, filename):
    input_path = INPUT_DIR / filename

    df = pd.read_csv(input_path)

    print("\n" + "=" * 65)
    print(f"BUILDING BASELINE FEATURES — {quarter}")
    print("=" * 65)

    original_count = len(df)

    # Parse date and target.
    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"], errors="coerce"
    )

    df["DepDel15"] = pd.to_numeric(
        df["DepDel15"], errors="coerce"
    )

    # Keep operated flights with known departure-delay labels.
    df = df[
        (df["Cancelled"] == 0)
        & (df["DepDel15"].isin([0, 1]))
    ].copy()

    print(f"Original records       : {original_count:,}")
    print(f"Records retained       : {len(df):,}")
    print(f"Records excluded       : {original_count - len(df):,}")
    print(f"Diverted flights kept  : {int(df['Diverted'].sum()):,}")

    # Calendar features.
    df["day_of_week"] = df["FlightDate"].dt.day_of_week
    df["day_of_month"] = df["FlightDate"].dt.day
    df["month"] = df["FlightDate"].dt.month
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Scheduled departure and arrival time.
    dep_time = parse_hhmm(df["CRSDepTime"])
    arr_time = parse_hhmm(df["CRSArrTime"])

    df["dep_hour_sin"] = np.sin(2 * np.pi * dep_time / 24)
    df["dep_hour_cos"] = np.cos(2 * np.pi * dep_time / 24)

    df["arr_hour_sin"] = np.sin(2 * np.pi * arr_time / 24)
    df["arr_hour_cos"] = np.cos(2 * np.pi * arr_time / 24)

    # Scheduled flight duration and distance.
    df["scheduled_duration"] = pd.to_numeric(
        df["CRSElapsedTime"], errors="coerce"
    )

    df["distance"] = pd.to_numeric(
        df["Distance"], errors="coerce"
    )

    # Keep only features available from the published schedule
    # and the prediction date.
    feature_columns = [
    # Flight identity — required for exact target matching
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",

    # Scheduled flight information
    "CRSArrTime",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dep_hour_sin",
    "dep_hour_cos",
    "arr_hour_sin",
    "arr_hour_cos",
    "scheduled_duration",
    "distance",

    # Delay classification target
    "DepDel15",
    ]

    output = df[feature_columns].copy()

    # Drop rows with invalid scheduled-time or numeric features.
    required_numeric = [
        "dep_hour_sin",
        "dep_hour_cos",
        "arr_hour_sin",
        "arr_hour_cos",
        "scheduled_duration",
        "distance",
    ]

    before_drop = len(output)

    output = output.dropna(
        subset=required_numeric + ["Origin", "Dest", "FlightDate"]
    )

    print(f"Rows removed for invalid features: {before_drop - len(output):,}")
    print(f"Final feature records: {len(output):,}")

    print("\nTarget distribution:")
    print(output["DepDel15"].value_counts().sort_index())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"aa_baseline_{quarter.lower()}_2025.csv"

    output.to_csv(output_path, index=False)

    print(f"\nSaved: {output_path}")
    print(f"Output columns: {len(output.columns)}")

    return len(output)


def main():
    print("=" * 65)
    print("AIRRECOVER AI — BASELINE FEATURE ENGINEERING")
    print("=" * 65)

    counts = {}

    for quarter, filename in QUARTERS.items():
        counts[quarter] = build_features(quarter, filename)

    print("\n" + "=" * 65)
    print("BASELINE FEATURE DATASET SUMMARY")
    print("=" * 65)

    for quarter, count in counts.items():
        print(f"{quarter}: {count:,}")

    print(f"Total: {sum(counts.values()):,}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nFeature engineering completed successfully!")


if __name__ == "__main__":
    main()
