
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "staging_q1_q3"
)

FILES = {
    "Q1": "aa_flights_q1_2025.csv",
    "Q2": "aa_flights_q2_2025.csv",
    "Q3": "aa_flights_q3_2025.csv",
}

CANDIDATE_FEATURES = [
    "FlightDate",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "Origin",
    "Dest",
    "Flight_Number_Reporting_Airline",
    "Tail_Number",
]

TARGET = "DepDel15"

EXCLUDED_FEATURES = [
    "DepTime",
    "DepDelay",
    "DepDelayMinutes",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "TaxiIn",
    "ArrTime",
    "ArrDelay",
    "ArrDelayMinutes",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "ActualElapsedTime",
    "AirTime",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]


def inspect_dataset(quarter, filename):
    path = DATA_DIR / filename
    df = pd.read_csv(path)

    print("\n" + "=" * 75)
    print(f"{quarter} FEATURE READINESS")
    print("=" * 75)

    print(f"Total records: {len(df):,}")

    print("\nTARGET DISTRIBUTION")
    print("-" * 50)

    known = df[TARGET].notna().sum()

    print(f"Known labels  : {known:,}")
    print(f"Missing labels: {df[TARGET].isna().sum():,}")

    print("\nTarget percentages:")
    print(
        (df[TARGET].value_counts(normalize=True) * 100)
        .sort_index()
        .round(2)
    )

    print("\nCANDIDATE FEATURE AUDIT")
    print("-" * 75)

    rows = []

    for col in CANDIDATE_FEATURES:
        if col not in df.columns:
            continue

        rows.append({
            "Feature": col,
            "Data Type": str(df[col].dtype),
            "Missing": int(df[col].isna().sum()),
            "Missing %": round(df[col].isna().mean() * 100, 2),
            "Unique Values": int(df[col].nunique()),
        })

    report = pd.DataFrame(rows)
    print(report.to_string(index=False))

    print("\nCANCELLATION / DIVERSION")
    print("-" * 50)
    print(f"Cancelled: {int(df['Cancelled'].sum()):,}")
    print(f"Diverted : {int(df['Diverted'].sum()):,}")

    print("\nEXCLUDED POST-EVENT FEATURE AUDIT")
    print("-" * 75)

    for col in EXCLUDED_FEATURES:
        if col in df.columns:
            print(
                f"{col:30} "
                f"missing={df[col].isna().mean() * 100:6.2f}%"
            )


def main():
    print("=" * 75)
    print("AIRRECOVER AI — FEATURE READINESS ASSESSMENT")
    print("=" * 75)

    for quarter, filename in FILES.items():
        inspect_dataset(quarter, filename)

    print("\n" + "=" * 75)
    print("ASSESSMENT COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
