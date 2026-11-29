
from pathlib import Path
import zipfile
import glob

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "historical"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "historical"

OUTPUT_FILE = OUTPUT_DIR / "aa_flights_q1_2025.csv"

CHUNK_SIZE = 100_000

# Columns essential to our initial dataset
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

# Additional operational features, when available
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


NUMERIC_COLUMNS = [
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
# DATA LOADING
# --------------------------------------------------

def load_american_airlines_data(zip_path):
    """Read a BTS ZIP archive and retain AA flight records."""

    print(f"\nProcessing: {zip_path.name}")

    monthly_chunks = []
    aa_record_count = 0

    with zipfile.ZipFile(zip_path, "r") as archive:

        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(
                f"Expected one CSV in {zip_path.name}, "
                f"found {len(csv_files)}"
            )

        csv_name = csv_files[0]

        # Read the CSV header first
        with archive.open(csv_name) as csv_file:
            header = pd.read_csv(csv_file, nrows=0)

        available_columns = set(header.columns)

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in available_columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns in {zip_path.name}: "
                f"{missing_columns}"
            )

        selected_columns = (
            REQUIRED_COLUMNS
            + [
                col for col in OPTIONAL_COLUMNS
                if col in available_columns
            ]
        )

        print(f"Available selected columns: {len(selected_columns)}")

        # Read in chunks to control memory usage
        with archive.open(csv_name) as csv_file:

            for chunk in pd.read_csv(
                csv_file,
                usecols=selected_columns,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            ):

                aa_chunk = chunk[
                    chunk["Reporting_Airline"].eq("AA")
                ].copy()

                if not aa_chunk.empty:
                    aa_record_count += len(aa_chunk)
                    monthly_chunks.append(aa_chunk)

    if not monthly_chunks:
        raise ValueError(
            f"No American Airlines records found in {zip_path.name}"
        )

    monthly_data = pd.concat(
        monthly_chunks,
        ignore_index=True
    )

    print(f"American Airlines records: {aa_record_count:,}")

    return monthly_data


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

def clean_data(df):
    """Apply basic type conversions and data-quality checks."""

    print("\nCleaning records...")

    df = df.copy()

    # Convert flight date
    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"],
        errors="coerce"
    )

    # Convert operational measurements to numeric values
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # Standardize text fields
    for column in ["Origin", "Dest", "Reporting_Airline"]:
        df[column] = df[column].astype("string").str.strip().str.upper()

    # Remove records without essential identifying information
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

    print(f"Records removed for missing essential fields: {removed:,}")

    # Keep cancelled and diverted records.
    # Missing actual timings are expected for some disruptions.

    return df


# --------------------------------------------------
# VALIDATION AND REPORTING
# --------------------------------------------------

def print_data_report(df):

    print("\n" + "=" * 55)
    print("AIRRECOVER AI — HISTORICAL DATA REPORT")
    print("=" * 55)

    print(f"Total AA flight records : {len(df):,}")

    print(
        f"Date range              : "
        f"{df['FlightDate'].min().date()} to "
        f"{df['FlightDate'].max().date()}"
    )

    print(
        f"Unique origin airports  : "
        f"{df['Origin'].nunique()}"
    )

    print(
        f"Unique destination airports: "
        f"{df['Dest'].nunique()}"
    )

    print(
        f"Cancelled flights       : "
        f"{int(df['Cancelled'].fillna(0).sum()):,}"
    )

    print(
        f"Diverted flights        : "
        f"{int(df['Diverted'].fillna(0).sum()):,}"
    )

    if "Tail_Number" in df.columns:
        print(
            f"Unique aircraft tails   : "
            f"{df['Tail_Number'].nunique()}"
        )

    print("\nMissing values in selected columns:")

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if missing.empty:
        print("No missing values.")
    else:
        print(missing.to_string())

    print("=" * 55)


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    zip_files = sorted(
        glob.glob(str(RAW_DATA_DIR / "*.zip"))
    )

    if not zip_files:
        raise FileNotFoundError(
            f"No ZIP files found in {RAW_DATA_DIR}"
        )

    print("=" * 55)
    print("AIRRECOVER AI — BTS DATA CLEANING PIPELINE")
    print("=" * 55)

    monthly_data = []

    for zip_file in zip_files:

        monthly_df = load_american_airlines_data(
            Path(zip_file)
        )

        monthly_data.append(monthly_df)

    print("\nCombining monthly records...")

    combined_df = pd.concat(
        monthly_data,
        ignore_index=True
    )

    print(f"Records before cleaning: {len(combined_df):,}")

    final_df = clean_data(combined_df)

    print_data_report(final_df)

    # Save processed dataset
    final_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nSaved dataset to:\n{OUTPUT_FILE}")
    print(f"Final dataset size: {OUTPUT_FILE.stat().st_size / (1024**2):.2f} MB")

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
