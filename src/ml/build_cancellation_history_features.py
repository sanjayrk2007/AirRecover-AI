from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_FILE = (
    ROOT / "data/processed/historical/staging_q1_q3/"
    / "aa_flights_2025_q1_q3.csv"
)

DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/cancellation_history"

QUARTERS = ["q1", "q2", "q3"]


def load_historical_data():
    df = pd.read_csv(HISTORICAL_FILE)

    df["FlightDate"] = pd.to_datetime(
        df["FlightDate"], errors="coerce"
    )
    df["Cancelled"] = pd.to_numeric(
        df["Cancelled"], errors="coerce"
    )

    df = df.dropna(
        subset=["FlightDate", "Cancelled", "Origin", "Dest"]
    ).copy()

    df = df[df["Cancelled"].isin([0, 1])].copy()
    df["Cancelled"] = df["Cancelled"].astype(int)

    return df


def create_daily_aggregates(df, group_columns):
    return (
        df.groupby(group_columns + ["FlightDate"], as_index=False)
        .agg(
            scheduled_flights=("Cancelled", "size"),
            cancelled_flights=("Cancelled", "sum"),
        )
    )


def build_rolling_features(daily, group_columns, prefix, date_index):
    results = []

    for key, group in daily.groupby(group_columns, sort=False):
        if not isinstance(key, tuple):
            key = (key,)

        indexed = (
            group.set_index("FlightDate")
            .reindex(date_index)
        )

        scheduled = indexed["scheduled_flights"].fillna(0)
        cancelled = indexed["cancelled_flights"].fillna(0)

        features = pd.DataFrame(index=date_index)
        features["FlightDate"] = date_index

        for window in (7, 28):
            past_scheduled = (
                scheduled.shift(1)
                .rolling(window=window, min_periods=1)
                .sum()
            )

            past_cancelled = (
                cancelled.shift(1)
                .rolling(window=window, min_periods=1)
                .sum()
            )

            valid_scheduled = past_scheduled.where(
                past_scheduled > 0
            )

            features[f"{prefix}_cancel_rate_{window}d"] = (
                past_cancelled / valid_scheduled
            )

            features[f"{prefix}_scheduled_flights_{window}d"] = (
                past_scheduled
            )

        for column, value in zip(group_columns, key):
            features[column] = value

        results.append(features.reset_index(drop=True))

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)


def main():
    print("=" * 65)
    print("AIRRECOVER AI — HISTORICAL CANCELLATION FEATURES")
    print("=" * 65)

    historical = load_historical_data()

    print(f"Scheduled flights loaded: {len(historical):,}")
    print(
        f"Historical cancellations: "
        f"{historical['Cancelled'].sum():,.0f}"
    )

    date_index = pd.date_range(
        historical["FlightDate"].min(),
        historical["FlightDate"].max(),
        freq="D",
    )

    print("\nBuilding airport cancellation history...")
    airport_daily = create_daily_aggregates(
        historical, ["Origin"]
    )

    airport_features = build_rolling_features(
        airport_daily,
        ["Origin"],
        "origin",
        date_index,
    )

    print("Building route cancellation history...")
    route_daily = create_daily_aggregates(
        historical, ["Origin", "Dest"]
    )

    route_features = build_rolling_features(
        route_daily,
        ["Origin", "Dest"],
        "route",
        date_index,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []

    for quarter in QUARTERS:
        path = DATA_DIR / f"cancellation_{quarter}_2025.csv"
        df = pd.read_csv(path)

        df["FlightDate"] = pd.to_datetime(
            df["FlightDate"], errors="coerce"
        )

        original_count = len(df)

        df = df.merge(
            airport_features,
            on=["Origin", "FlightDate"],
            how="left",
            validate="many_to_one",
        )

        df = df.merge(
            route_features,
            on=["Origin", "Dest", "FlightDate"],
            how="left",
            validate="many_to_one",
        )

        if len(df) != original_count:
            raise ValueError(
                f"{quarter}: Row count changed after merging."
            )

        output_path = (
            REPORT_DIR / f"cancellation_{quarter}_with_history.csv"
        )

        df.to_csv(output_path, index=False)

        feature_columns = [
            "origin_cancel_rate_7d",
            "origin_cancel_rate_28d",
            "route_cancel_rate_7d",
            "route_cancel_rate_28d",
        ]

        print(f"\n{quarter.upper()}")
        print(f"Rows: {len(df):,}")
        print(
            "Missing cancellation-history features:\n"
            + df[feature_columns].isna().mean()
            .mul(100).round(3).to_string()
        )
        print(f"Saved: {output_path.relative_to(ROOT)}")

        summaries.append({
            "quarter": quarter.upper(),
            "rows": len(df),
            **{
                col + "_missing_pct":
                    df[col].isna().mean() * 100
                for col in feature_columns
            },
        })

    pd.DataFrame(summaries).to_csv(
        REPORT_DIR / "feature_summary.csv",
        index=False,
    )

    print("\nHistorical cancellation features generated.")


if __name__ == "__main__":
    main()
