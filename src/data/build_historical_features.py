
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "staging_q1_q3"
)

BASELINE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "baseline"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ml"
    / "advanced"
)

HISTORICAL_FILE = "aa_flights_2025_q1_q3.csv"

QUARTERS = {
    "Q1": "aa_baseline_q1_2025.csv",
    "Q2": "aa_baseline_q2_2025.csv",
    "Q3": "aa_baseline_q3_2025.csv",
}


def prepare_historical_data():
    """Load completed historical flights for feature generation."""

    path = HISTORICAL_DIR / HISTORICAL_FILE
    df = pd.read_csv(path)

    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"], errors="coerce"
    )
    df["DepDelay"] = pd.to_numeric(
        df["DepDelay"], errors="coerce"
    )
    df["DepDelayMinutes"] = pd.to_numeric(
        df["DepDelayMinutes"], errors="coerce"
    )
    df["Cancelled"] = pd.to_numeric(
        df["Cancelled"], errors="coerce"
    )

    # Only use operated flights with an observed departure delay.
    # Diverted flights are retained because their departure delay
    # is still a meaningful historical observation.
    df = df[
        (df["Cancelled"] == 0)
        & df["DepDelay"].notna()
        & df["DepDelayMinutes"].notna()
        & df["FlightDate"].notna()
    ].copy()

    df["is_delayed"] = (
        df["DepDelay"] >= 15
    ).astype(int)

    print(f"Historical flights available: {len(df):,}")

    return df


def create_daily_aggregates(df, group_columns):
    """Aggregate completed flights by entity and calendar date."""

    daily = (
        df.groupby(group_columns + ["FlightDate"], as_index=False)
        .agg(
            flight_count=("DepDelay", "count"),
            delayed_count=("is_delayed", "sum"),
            delay_sum=("DepDelayMinutes", "sum"),
        )
    )

    return daily



def build_rolling_features(daily, group_columns, prefix, date_index):
    """
    Generate trailing 7-day and 28-day statistics.

    shift(1) ensures that the current date is never included.
    Missing calendar dates are treated as zero flights.
    """

    results = []

    for key, group in daily.groupby(group_columns, sort=False):

        if not isinstance(key, tuple):
            key = (key,)

        indexed = (
            group.set_index("FlightDate")
            .reindex(date_index)
        )

        flights = indexed["flight_count"].fillna(0)
        delayed = indexed["delayed_count"].fillna(0)
        delay_sum = indexed["delay_sum"].fillna(0)

        # IMPORTANT: Use date_index as the DataFrame index.
        # This ensures rolling Series align correctly by date.
        features = pd.DataFrame(index=date_index)
        features["FlightDate"] = date_index

        for window in (7, 28):

            past_flights = (
                flights.shift(1)
                .rolling(window=window, min_periods=1)
                .sum()
            )

            past_delayed = (
                delayed.shift(1)
                .rolling(window=window, min_periods=1)
                .sum()
            )

            past_delay_sum = (
                delay_sum.shift(1)
                .rolling(window=window, min_periods=1)
                .sum()
            )

            valid_flights = past_flights.where(
                past_flights > 0
            )

            features[f"{prefix}_flights_{window}d"] = past_flights

            features[f"{prefix}_delay_rate_{window}d"] = (
                past_delayed / valid_flights
            )

            features[f"{prefix}_avg_dep_delay_{window}d"] = (
                past_delay_sum / valid_flights
            )

        for column, value in zip(group_columns, key):
            features[column] = value

        results.append(features.reset_index(drop=True))

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


def build_all_historical_features(historical):
    """Create airport-level and route-level historical features."""

    date_index = pd.date_range(
        historical["FlightDate"].min(),
        historical["FlightDate"].max(),
        freq="D",
    )

    print("\nBuilding airport-level daily statistics...")

    airport_daily = create_daily_aggregates(
        historical,
        ["Origin"],
    )

    airport_features = build_rolling_features(
        airport_daily,
        ["Origin"],
        "origin",
        date_index,
    )

    print("Airport features generated.")

    print("\nBuilding route-level daily statistics...")

    route_daily = create_daily_aggregates(
        historical,
        ["Origin", "Dest"],
    )

    route_features = build_rolling_features(
        route_daily,
        ["Origin", "Dest"],
        "route",
        date_index,
    )

    print("Route features generated.")

    return airport_features, route_features


def process_quarter(
    quarter,
    filename,
    airport_features,
    route_features,
):
    """Merge historical features into one baseline quarter."""

    baseline_path = BASELINE_DIR / filename
    df = pd.read_csv(baseline_path)

    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"], errors="coerce"
    )

    original_count = len(df)

    # Merge origin-airport historical features.
    df = df.merge(
        airport_features,
        on=["Origin", "FlightDate"],
        how="left",
        validate="many_to_one",
    )

    # Merge origin-destination route historical features.
    df = df.merge(
        route_features,
        on=["Origin", "Dest", "FlightDate"],
        how="left",
        validate="many_to_one",
    )

    if len(df) != original_count:
        raise ValueError(
            f"{quarter}: Row count changed after feature merging."
        )

    # Save in chronological order.
    df = df.sort_values(
        ["FlightDate", "Origin", "Dest"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        OUTPUT_DIR
        / f"aa_advanced_{quarter.lower()}_2025.csv"
    )

    df.to_csv(output_path, index=False)

    historical_columns = [
        column for column in df.columns
        if column.startswith("origin_")
        or column.startswith("route_")
    ]

    print("\n" + "=" * 65)
    print(f"ADVANCED DATASET — {quarter}")
    print("=" * 65)

    print(f"Records             : {len(df):,}")
    print(f"Total columns       : {len(df.columns)}")
    print(f"Historical features : {len(historical_columns)}")
    print(
        f"Rows with no origin 7d history: "
        f"{df['origin_flights_7d'].isna().sum():,}"
    )
    print(
        f"Rows with no route 7d history : "
        f"{df['route_flights_7d'].isna().sum():,}"
    )

    print(f"Saved: {output_path}")

    return len(df)


def main():
    print("=" * 65)
    print("AIRRECOVER AI — HISTORICAL FEATURE ENGINEERING")
    print("=" * 65)

    historical = prepare_historical_data()

    airport_features, route_features = (
        build_all_historical_features(historical)
    )

    counts = {}

    for quarter, filename in QUARTERS.items():
        counts[quarter] = process_quarter(
            quarter,
            filename,
            airport_features,
            route_features,
        )

    print("\n" + "=" * 65)
    print("ADVANCED FEATURE DATASET SUMMARY")
    print("=" * 65)

    for quarter, count in counts.items():
        print(f"{quarter}: {count:,}")

    print(f"Total: {sum(counts.values()):,}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print("\nHistorical feature engineering completed!")


if __name__ == "__main__":
    main()

