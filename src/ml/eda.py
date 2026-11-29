from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ADVANCED_DIR = PROJECT_ROOT / "data/processed/ml/advanced"
HISTORICAL_DIR = (
    PROJECT_ROOT / "data/processed/historical/staging_q1_q3"
)
REPORT_DIR = PROJECT_ROOT / "reports/level_3"
FIGURE_DIR = REPORT_DIR / "figures"
METRIC_DIR = REPORT_DIR / "metrics"
QUARTERS = ["q1", "q2", "q3"]
def load_datasets():
    advanced_frames = []
    historical_frames = []

    for quarter in QUARTERS:
        advanced_path = (
            ADVANCED_DIR / f"aa_advanced_{quarter}_2025.csv"
        )
        historical_path = (
            HISTORICAL_DIR / f"aa_flights_{quarter}_2025.csv"
        )

        if not advanced_path.exists():
            raise FileNotFoundError(advanced_path)

        if not historical_path.exists():
            raise FileNotFoundError(historical_path)

        advanced = pd.read_csv(advanced_path)
        historical = pd.read_csv(historical_path)

        advanced_frames.append(advanced)
        historical_frames.append(historical)

        print(
            f"{quarter.upper()}: "
            f"{len(advanced):,} advanced rows | "
            f"{len(historical):,} historical rows"
        )

    advanced = pd.concat(
        advanced_frames, ignore_index=True
    )

    historical = pd.concat(
        historical_frames, ignore_index=True
    )

    advanced["FlightDate"] = pd.to_datetime(
        advanced["FlightDate"], errors="coerce"
    )

    historical["FlightDate"] = pd.to_datetime(
        historical["FlightDate"], errors="coerce"
    )

    return advanced, historical


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight"
    )
    plt.close()


def plot_class_distribution(df):
    counts = (
        df["DepDel15"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    plt.figure(figsize=(7, 5))
    plt.bar(
        ["On time / under 15 min", "Delayed >= 15 min"],
        counts.values
    )
    plt.title("Departure Delay Classification Target")
    plt.ylabel("Flight count")
    plt.xticks(rotation=10)
    save_plot("01_delay_class_distribution.png")


def plot_delay_distribution(historical):
    delays = pd.to_numeric(
        historical["DepDelayMinutes"],
        errors="coerce"
    ).dropna()

    delays = delays[delays >= 0]

    # Limit the visualization to the 99th percentile.
    # Original observations are retained in the dataset.
    upper = delays.quantile(0.99)

    plt.figure(figsize=(9, 5))
    plt.hist(
        delays[delays <= upper],
        bins=60
    )
    plt.title("Departure Delay Duration (up to 99th percentile)")
    plt.xlabel("Departure delay in minutes")
    plt.ylabel("Flight count")
    save_plot("02_delay_duration_distribution.png")


def plot_monthly_delay_rate(advanced):
    monthly = (
        advanced.assign(
            month=advanced["FlightDate"].dt.to_period("M")
        )
        .groupby("month")["DepDel15"]
        .mean()
        .mul(100)
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        monthly.index.astype(str),
        monthly.values,
        marker="o"
    )
    plt.title("Monthly Departure Delay Rate")
    plt.xlabel("Month")
    plt.ylabel("Delayed flights (%)")
    plt.xticks(rotation=45)
    save_plot("03_monthly_delay_rate.png")


def plot_monthly_cancellation_rate(historical):
    df = historical.copy()

    df["Cancelled"] = pd.to_numeric(
        df["Cancelled"], errors="coerce"
    )

    df = df.dropna(
        subset=["FlightDate", "Cancelled"]
    )

    monthly = (
        df.assign(
            month=df["FlightDate"].dt.to_period("M")
        )
        .groupby("month")["Cancelled"]
        .mean()
        .mul(100)
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        monthly.index.astype(str),
        monthly.values,
        marker="o"
    )
    plt.title("Monthly Cancellation Rate")
    plt.xlabel("Month")
    plt.ylabel("Cancelled flights (%)")
    plt.xticks(rotation=45)
    save_plot("04_monthly_cancellation_rate.png")


def plot_missing_values(advanced):
    missing = (
        advanced.isna()
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    missing = missing[missing > 0]

    plt.figure(figsize=(11, 6))
    plt.barh(missing.index, missing.values)
    plt.title("Advanced Dataset Missing Values")
    plt.xlabel("Missing values (%)")
    plt.gca().invert_yaxis()
    save_plot("05_missing_values.png")


def plot_correlation(advanced):
    numeric = advanced.select_dtypes(
        include=[np.number]
    )

    corr = numeric.corr()

    plt.figure(figsize=(13, 10))
    image = plt.imshow(
        corr,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    plt.colorbar(image, label="Correlation")
    plt.xticks(
        range(len(corr.columns)),
        corr.columns,
        rotation=90
    )
    plt.yticks(
        range(len(corr.columns)),
        corr.columns
    )

    plt.title("Numeric Feature Correlation Matrix")
    save_plot("06_correlation_matrix.png")


def generate_statistics(advanced, historical):
    delay = pd.to_numeric(
        historical["DepDelayMinutes"],
        errors="coerce"
    ).dropna()

    cancelled = pd.to_numeric(
        historical["Cancelled"],
        errors="coerce"
    ).dropna()

    target = advanced["DepDel15"]

    stats = {
        "advanced_records": len(advanced),
        "historical_records": len(historical),
        "delay_target_known": int(target.notna().sum()),
        "delay_class_0": int((target == 0).sum()),
        "delay_class_1": int((target == 1).sum()),
        "delay_rate_percent": round(
            target.mean() * 100, 3
        ),
        "cancellation_records_known": len(cancelled),
        "cancellations": int(cancelled.sum()),
        "cancellation_rate_percent": round(
            cancelled.mean() * 100, 3
        ),
        "delay_median_minutes": round(
            delay.median(), 3
        ),
        "delay_p90_minutes": round(
            delay.quantile(0.90), 3
        ),
        "delay_p95_minutes": round(
            delay.quantile(0.95), 3
        ),
        "delay_p99_minutes": round(
            delay.quantile(0.99), 3
        ),
    }

    return stats


def generate_report(stats, advanced, historical):
    lines = [
        "# AirRecover AI — Level 3 EDA Report",
        "",
        "## Dataset overview",
        "",
    ]

    for key, value in stats.items():
        lines.append(f"- **{key}:** {value:,}" if isinstance(
            value, int
        ) else f"- **{key}:** {value}")

    lines += [
        "",
        "## Missing values",
        "",
        "| Feature | Missing count | Missing % |",
        "|---|---:|---:|",
    ]

    missing = advanced.isna().sum()

    for col in missing.index:
        count = int(missing[col])
        pct = count / len(advanced) * 100

        lines.append(
            f"| {col} | {count:,} | {pct:.3f}% |"
        )

    lines += [
        "",
        "## Cancellation label availability",
        "",
        "Cancellation analysis uses the historical staging "
        "dataset, not the advanced delay-classification dataset. "
        "This preserves cancelled flights as valid cancellation "
        "target observations.",
        "",
        "## Important limitations",
        "",
        "- These are historical BTS observations, not live airline data.",
        "- Q3 is not yet being treated as a model test set in this EDA.",
        "- Correlation does not establish predictive importance.",
        "- Extreme delays are visualized with a 99th-percentile "
        "display cutoff; source observations are not deleted.",
        "- Historical aggregates must be checked against the "
        "intended prediction-time cutoff before model training.",
    ]

    (REPORT_DIR / "eda_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("AIRRECOVER AI — LEVEL 3 EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    advanced, historical = load_datasets()

    print("\nGenerating plots...")

    plot_class_distribution(advanced)
    plot_delay_distribution(historical)
    plot_monthly_delay_rate(advanced)
    plot_monthly_cancellation_rate(historical)
    plot_missing_values(advanced)
    plot_correlation(advanced)

    stats = generate_statistics(
        advanced,
        historical
    )

    pd.DataFrame(
        [stats]
    ).to_csv(
        METRIC_DIR / "eda_summary.csv",
        index=False
    )

    generate_report(
        stats,
        advanced,
        historical
    )

    print("\nEDA SUMMARY")
    print("-" * 45)

    for key, value in stats.items():
        print(f"{key:35}: {value}")

    print("\nGenerated files:")
    print(f"Figures : {FIGURE_DIR}")
    print(f"Metrics : {METRIC_DIR}")
    print(f"Report  : {REPORT_DIR / 'eda_report.md'}")

    print("\nEDA completed successfully.")


if __name__ == "__main__":
    main()
