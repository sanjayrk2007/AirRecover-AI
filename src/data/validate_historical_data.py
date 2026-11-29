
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
    "COMBINED": "aa_flights_2025_q1_q3.csv",
}

IDENTITY_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
]

EXPECTED_DATES = {
    "Q1": ("2025-01-01", "2025-03-31"),
    "Q2": ("2025-04-01", "2025-06-30"),
    "Q3": ("2025-07-01", "2025-09-30"),
    "COMBINED": ("2025-01-01", "2025-09-30"),
}


def validate_dataset(name, filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    df = pd.read_csv(path)
    df["FlightDate"] = pd.to_datetime(df["FlightDate"], errors="coerce")

    print("\n" + "=" * 65)
    print(f"{name} DATASET VALIDATION")
    print("=" * 65)

    print(f"Records              : {len(df):,}")
    print(f"Columns              : {len(df.columns)}")
    print(f"Date range           : {df['FlightDate'].min()} to {df['FlightDate'].max()}")
    print(f"Unique origin airports: {df['Origin'].nunique()}")
    print(f"Unique destination airports: {df['Dest'].nunique()}")
    print(f"Unique aircraft tails: {df['Tail_Number'].nunique()}")
    print(f"Missing aircraft tails: {df['Tail_Number'].isna().sum():,}")

    missing_essential = df[
        ["FlightDate", "Reporting_Airline", "Origin", "Dest"]
    ].isna().any(axis=1).sum()

    print(f"Missing essential fields: {missing_essential:,}")

    duplicates = df.duplicated(
        subset=IDENTITY_COLUMNS
    ).sum()

    print(f"Potential duplicate records: {duplicates:,}")

    print("\nCANCELLATION AND DIVERSION")
    print("--------------------------")
    print(f"Cancelled flights: {int(df['Cancelled'].sum()):,}")
    print(f"Diverted flights : {int(df['Diverted'].sum()):,}")

    print("\nDEPARTURE DELAY TARGET")
    print("---------------------")

    target_counts = df["DepDel15"].value_counts(dropna=False).sort_index()
    print(target_counts)

    known_labels = df["DepDel15"].notna().sum()

    if known_labels:
        percentages = (
            df["DepDel15"]
            .value_counts(normalize=True)
            .sort_index() * 100
        )
        print("\nKnown-label percentages:")
        print(percentages.round(2))

    expected_start, expected_end = EXPECTED_DATES[name]

    actual_start = df["FlightDate"].min()
    actual_end = df["FlightDate"].max()

    date_check = (
        str(actual_start.date()) == expected_start
        and str(actual_end.date()) == expected_end
    )

    print("\nVALIDATION CHECKS")
    print("-----------------")
    print(f"Expected date range: {date_check}")
    print(f"All records are AA : {df['Reporting_Airline'].eq('AA').all()}")
    print(f"No essential nulls : {missing_essential == 0}")
    print(f"No potential duplicates: {duplicates == 0}")

    return len(df)


def main():
    print("=" * 65)
    print("AIRRECOVER AI — Q1 TO Q3 DATA VALIDATION")
    print("=" * 65)

    counts = {}

    for name, filename in FILES.items():
        counts[name] = validate_dataset(name, filename)

    print("\n" + "=" * 65)
    print("CROSS-DATASET VALIDATION")
    print("=" * 65)

    quarterly_total = counts["Q1"] + counts["Q2"] + counts["Q3"]

    print(f"Q1 + Q2 + Q3 records : {quarterly_total:,}")
    print(f"Combined file records: {counts['COMBINED']:,}")
    print(f"Record count matches : {quarterly_total == counts['COMBINED']}")

    if quarterly_total != counts["COMBINED"]:
        print("\nWARNING: Quarterly and combined record counts do not match.")

    print("\nValidation run completed.")


if __name__ == "__main__":
    main()

