
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/cancellation_drift"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    quarters = []

    for quarter in ["q1", "q2", "q3"]:
        df = pd.read_csv(
            DATA_DIR / f"cancellation_{quarter}_2025.csv"
        )
        df["quarter"] = quarter.upper()
        quarters.append(df)

    data = pd.concat(quarters, ignore_index=True)

    print("\nMONTHLY CANCELLATION RATES")
    monthly = (
        data.groupby(["quarter", "month"])
        .agg(
            flights=("Cancelled", "size"),
            cancellations=("Cancelled", "sum"),
            cancellation_rate=("Cancelled", "mean"),
        )
        .reset_index()
    )

    monthly["cancellation_rate_pct"] = (
        monthly["cancellation_rate"] * 100
    )

    print(monthly.to_string(index=False))
    monthly.to_csv(
        REPORT_DIR / "monthly_cancellation_rates.csv",
        index=False,
    )

    print("\nTOP 15 ORIGINS BY CANCELLATION RATE")
    origin = (
        data.groupby("Origin")
        .agg(
            flights=("Cancelled", "size"),
            cancellations=("Cancelled", "sum"),
            cancellation_rate=("Cancelled", "mean"),
        )
        .query("flights >= 500")
        .sort_values("cancellation_rate", ascending=False)
        .head(15)
    )

    print(origin.to_string())

    print("\nTOP 15 DESTINATIONS BY CANCELLATION RATE")
    destination = (
        data.groupby("Dest")
        .agg(
            flights=("Cancelled", "size"),
            cancellations=("Cancelled", "sum"),
            cancellation_rate=("Cancelled", "mean"),
        )
        .query("flights >= 500")
        .sort_values("cancellation_rate", ascending=False)
        .head(15)
    )

    print(destination.to_string())

    # Compare missingness in historical features by quarter.
    historical = [
        "origin_delay_rate_7d",
        "origin_delay_rate_28d",
        "route_delay_rate_7d",
        "route_delay_rate_28d",
    ]

    print("\nHISTORICAL FEATURE MISSINGNESS")
    print(
        data.groupby("quarter")[historical]
        .apply(lambda x: x.isna().mean() * 100)
        .round(3)
        .to_string()
    )

    print("\nReports saved.")


if __name__ == "__main__":
    main()
