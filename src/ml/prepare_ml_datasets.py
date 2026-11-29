from pathlib import Path
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_PATH = (
    ROOT
    / "data/processed/historical/staging_q1_q3/aa_flights_2025_q1_q3.csv"
)

ADVANCED_DIR = ROOT / "data/processed/ml/advanced"
OUTPUT_DIR = ROOT / "data/processed/ml/modeling"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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


# ============================================================
# IDENTITY NORMALIZATION
# ============================================================

def normalize_keys(df):
    df = df.copy()

    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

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


# ============================================================
# LOAD SOURCE DATA
# ============================================================

def load_historical():
    print("Loading historical source data...")

    df = pd.read_csv(HISTORICAL_PATH)
    df = normalize_keys(df)

    required = KEYS + [
        "DepDel15",
        "DepDelayMinutes",
        "Cancelled",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Historical dataset missing columns: {missing}"
        )

    if df[KEYS].isnull().any().any():
        raise ValueError("Historical source contains missing identity keys.")

    duplicates = df.duplicated(subset=KEYS).sum()

    if duplicates:
        raise ValueError(
            f"Historical source contains {duplicates} duplicate identity keys."
        )

    print(f"Historical source records: {len(df):,}")
    return df


# ============================================================
# BUILD DELAY DATASETS
# ============================================================

def build_delay_datasets(historical):

    for quarter in ["q1", "q2", "q3"]:

        print("\n" + "=" * 65)
        print(f"PREPARING {quarter.upper()} DATASETS")
        print("=" * 65)

        advanced_path = (
            ADVANCED_DIR
            / f"aa_advanced_{quarter}_2025.csv"
        )

        advanced = pd.read_csv(advanced_path)
        advanced = normalize_keys(advanced)

        missing = [
            c for c in KEYS + MODEL_FEATURES + ["DepDel15"]
            if c not in advanced.columns
        ]

        if missing:
            raise ValueError(
                f"{quarter.upper()} advanced dataset missing: {missing}"
            )

        if advanced[KEYS].isnull().any().any():
            raise ValueError(
                f"{quarter.upper()} advanced dataset has missing keys."
            )

        if advanced.duplicated(subset=KEYS).any():
            raise ValueError(
                f"{quarter.upper()} advanced dataset has duplicate keys."
            )

        # Keep the original advanced target for consistency checking.
        advanced_target = advanced["DepDel15"].copy()

        advanced = advanced.drop(columns=["DepDel15"])

        # Retrieve labels from the original historical records.
        targets = historical[
            KEYS + ["DepDel15", "DepDelayMinutes"]
        ].copy()

        merged = advanced.merge(
            targets,
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        unmatched = (merged["_merge"] != "both").sum()

        if unmatched:
            raise ValueError(
                f"{quarter.upper()}: {unmatched} advanced rows "
                "could not be matched to historical records."
            )

        merged = merged.drop(columns=["_merge"])

        # Confirm the original classification labels agree.
        if not (
            advanced_target.reset_index(drop=True).equals(
                merged["DepDel15"].reset_index(drop=True)
            )
        ):
            raise ValueError(
                f"{quarter.upper()}: classification targets do not match."
            )

        if merged["DepDel15"].isnull().any():
            raise ValueError(
                f"{quarter.upper()}: missing classification targets."
            )

        # Remove duplicate columns introduced by historical feature merges
        merged = merged.drop(columns=["Origin.1", "Dest.1"], errors="ignore")

        # ----------------------------------------------------
        # CLASSIFICATION DATASET
        # ----------------------------------------------------

        classification_columns = (
            KEYS + MODEL_FEATURES + ["DepDel15"]
        )

        classification = merged[
            classification_columns
        ].copy()

        classification_path = (
            OUTPUT_DIR
            / f"delay_classification_{quarter}_2025.csv"
        )

        classification.to_csv(
            classification_path, index=False
        )

        # ----------------------------------------------------
        # REGRESSION DATASET
        # ----------------------------------------------------

        regression = merged[
            merged["DepDelayMinutes"].notna()
        ].copy()

        regression_columns = (
            KEYS + MODEL_FEATURES + ["DepDelayMinutes"]
        )

        regression = regression[
            regression_columns
        ].copy()

        regression_path = (
            OUTPUT_DIR
            / f"delay_regression_{quarter}_2025.csv"
        )

        regression.to_csv(
            regression_path, index=False
        )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print(f"Advanced records          : {len(advanced):,}")
        print(f"Matched records           : {len(merged):,}")
        print(
            "Classification records   : "
            f"{len(classification):,}"
        )
        print(
            "Regression records       : "
            f"{len(regression):,}"
        )
        print(
            "Missing regression labels: "
            f"{merged['DepDelayMinutes'].isna().sum():,}"
        )

        print(
            "Delay rate                : "
            f"{classification['DepDel15'].mean() * 100:.2f}%"
        )

        print(f"Saved classification: {classification_path}")
        print(f"Saved regression    : {regression_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("AIRRECOVER AI — ML DATASET PREPARATION")
    print("=" * 65)

    historical = load_historical()

    build_delay_datasets(historical)

    print("\n" + "=" * 65)
    print("DELAY DATASET PREPARATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
