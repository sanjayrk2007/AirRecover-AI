
from pathlib import Path
import zipfile

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "historical"

# Temporary output location.
# Existing processed datasets will remain untouched.
OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "staging_q1_q3"
)

YEAR = 2025
CHUNK_SIZE = 100_000

EXPECTED_MONTHS = list(range(1, 10))

MONTH_TO_QUARTER = {
    1: "q1",
    2: "q1",
    3: "q1",
    4: "q2",
    5: "q2",
    6: "q2",
    7: "q3",
    8: "q3",
    9: "q3",
}

REQUIRED_COLUMNS = [
    "Reporting_Airline",
    "FlightDate",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "Cancelled",
    "Diverted",
]

OPTIONAL_COLUMNS = [
    "Flight_Number_Reporting_Airline",
    "Tail_Number",
    "DepTime",
    "ArrTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "TaxiIn",
    "ArrDelay",
    "ArrDelayMinutes",
    "ArrDel15",
    "CancellationCode",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "Distance",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

OUTPUT_COLUMNS = REQUIRED_COLUMNS + OPTIONAL_COLUMNS

NUMERIC_COLUMNS = [
    "Flight_Number_Reporting_Airline",
    "CRSDepTime",
    "CRSArrTime",
    "DepTime",
    "ArrTime",
    "DepDelay",
    "DepDelayMinutes",
    "DepDel15",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "TaxiIn",
    "ArrDelay",
    "ArrDelayMinutes",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "Distance",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]


# --------------------------------------------------
# FILE VALIDATION
# --------------------------------------------------

def get_monthly_files():

    monthly_files = {}

    for month in EXPECTED_MONTHS:

        filename = (
            "On_Time_Reporting_Carrier_On_Time_Performance_"
            f"1987_present_{YEAR}_{month}.zip"
        )

        filepath = RAW_DATA_DIR / filename

        if not filepath.exists():
            raise FileNotFoundError(
                f"Missing monthly archive: {filepath}"
            )

        monthly_files[month] = filepath

    print(f"Verified {len(monthly_files)}/9 monthly archives.")

    return monthly_files


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_chunk(df):

    df = df.copy()

    # Ensure a consistent schema across all months.
    df = df.reindex(columns=OUTPUT_COLUMNS)

    # Convert date.
    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"],
        errors="coerce",
    )

    # Convert numeric fields.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Standardize text fields.
    for column in [
        "Reporting_Airline",
        "Origin",
        "Dest",
    ]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.upper()
        )

    # Remove records without essential identifiers.
    before = len(df)

    df = df.dropna(
        subset=[
            "FlightDate",
            "Reporting_Airline",
            "Origin",
            "Dest",
        ]
    ).copy()

    removed = before - len(df)

    return df, removed


# --------------------------------------------------
# MONTHLY DATA PROCESSING
# --------------------------------------------------

def process_month(month, zip_path, quarter_counts):

    print("\n" + "=" * 60)
    print(f"PROCESSING MONTH: {month}/{YEAR}")
    print(f"Archive: {zip_path.name}")
    print("=" * 60)

    quarter = MONTH_TO_QUARTER[month]

    quarter_file = (
        OUTPUT_DIR
        / f"aa_flights_{quarter}_{YEAR}.csv"
    )

    combined_file = (
        OUTPUT_DIR
        / f"aa_flights_{YEAR}_q1_q3.csv"
    )

    monthly_count = 0
    removed_count = 0
    cancelled_count = 0
    diverted_count = 0

    with zipfile.ZipFile(zip_path, "r") as archive:

        csv_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in {zip_path.name}, "
                f"found {len(csv_files)}"
            )

        csv_name = csv_files[0]

        # Inspect header.
        with archive.open(csv_name) as csv_file:
            header = pd.read_csv(csv_file, nrows=0)

        available_columns = set(header.columns)

        missing_required = [
            column
            for column in REQUIRED_COLUMNS
            if column not in available_columns
        ]

        if missing_required:
            raise ValueError(
                f"Missing required columns in {zip_path.name}: "
                f"{missing_required}"
            )

        selected_columns = [
            column
            for column in OUTPUT_COLUMNS
            if column in available_columns
        ]

        print(f"Available source columns: {len(selected_columns)}")

        # Read and process in chunks.
        with archive.open(csv_name) as csv_file:

            for chunk in pd.read_csv(
                csv_file,
                usecols=selected_columns,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            ):

                # Filter American Airlines.
                aa_chunk = chunk[
                    chunk["Reporting_Airline"].eq("AA")
                ].copy()

                if aa_chunk.empty:
                    continue

                # Clean the current chunk.
                aa_chunk, removed = clean_chunk(aa_chunk)

                removed_count += removed

                if aa_chunk.empty:
                    continue

                monthly_count += len(aa_chunk)

                cancelled_count += int(
                    aa_chunk["Cancelled"].fillna(0).sum()
                )

                diverted_count += int(
                    aa_chunk["Diverted"].fillna(0).sum()
                )

                # Append to quarterly dataset.
                aa_chunk.to_csv(
                    quarter_file,
                    mode="a",
                    header=not quarter_file.exists(),
                    index=False,
                )

                # Append to combined Q1-Q3 dataset.
                aa_chunk.to_csv(
                    combined_file,
                    mode="a",
                    header=not combined_file.exists(),
                    index=False,
                )

    if monthly_count == 0:
        raise ValueError(
            f"No valid AA records found for month {month}"
        )

    quarter_counts[quarter] += monthly_count

    print(f"AA records processed : {monthly_count:,}")
    print(f"Records removed      : {removed_count:,}")
    print(f"Cancelled flights    : {cancelled_count:,}")
    print(f"Diverted flights     : {diverted_count:,}")


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    print("=" * 60)
    print("AIRRECOVER AI — Q1 TO Q3 HISTORICAL DATA PIPELINE")
    print("=" * 60)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    monthly_files = get_monthly_files()

    # Remove previous staging outputs so reruns don't append
    # duplicate records to an earlier pipeline execution.
    output_files = [
        OUTPUT_DIR / f"aa_flights_q{i}_{YEAR}.csv"
        for i in range(1, 4)
    ]

    output_files.append(
        OUTPUT_DIR / f"aa_flights_{YEAR}_q1_q3.csv"
    )

    for filepath in output_files:
        if filepath.exists():
            filepath.unlink()

    quarter_counts = {
        "q1": 0,
        "q2": 0,
        "q3": 0,
    }

    # Process one month at a time.
    for month, zip_path in monthly_files.items():

        process_month(
            month,
            zip_path,
            quarter_counts,
        )

    # Final summary.
    print("\n" + "=" * 60)
    print("AIRRECOVER AI — QUARTERLY DATA SUMMARY")
    print("=" * 60)

    total_records = 0

    for quarter, count in quarter_counts.items():

        total_records += count

        print(
            f"{quarter.upper()} records: {count:,}"
        )

    print("-" * 60)
    print(f"TOTAL Q1-Q3 RECORDS: {total_records:,}")

    combined_file = (
        OUTPUT_DIR
        / f"aa_flights_{YEAR}_q1_q3.csv"
    )

    print(
        f"\nCombined dataset size: "
        f"{combined_file.stat().st_size / (1024 ** 2):.2f} MB"
    )

    print(f"\nOutput directory:\n{OUTPUT_DIR}")

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
