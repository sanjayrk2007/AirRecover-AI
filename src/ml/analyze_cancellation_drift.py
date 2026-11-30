from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/cancellation_classification/baselines"
REPORT_DIR = ROOT / "reports/level_3/cancellation_drift"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "day_of_week", "day_of_month", "month", "is_weekend",
    "dep_hour_sin", "dep_hour_cos", "arr_hour_sin", "arr_hour_cos",
    "scheduled_duration", "distance",
    "origin_flights_7d", "origin_delay_rate_7d",
    "origin_avg_dep_delay_7d", "origin_flights_28d",
    "origin_delay_rate_28d", "origin_avg_dep_delay_28d",
    "route_flights_7d", "route_delay_rate_7d",
    "route_avg_dep_delay_7d", "route_flights_28d",
    "route_delay_rate_28d", "route_avg_dep_delay_28d",
]

CATEGORICAL = ["Origin", "Dest"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Cancelled"


def load_data(quarter):
    return pd.read_csv(DATA_DIR / f"cancellation_{quarter}_2025.csv")


def calculate_psi(reference, current, bins=10):
    reference = reference.dropna()
    current = current.dropna()

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    edges = np.unique(
        np.quantile(reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 3:
        return np.nan

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = pd.cut(
        reference, bins=edges, include_lowest=True
    ).value_counts(sort=False)

    cur_counts = pd.cut(
        current, bins=edges, include_lowest=True
    ).value_counts(sort=False)

    ref_pct = np.maximum(ref_counts / len(reference), 0.0001)
    cur_pct = np.maximum(cur_counts / len(current), 0.0001)

    return float(
        ((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)).sum()
    )


def main():
    q1 = load_data("q1")
    q2 = load_data("q2")

    print("=" * 75)
    print("CANCELLATION MODEL — TEMPORAL DRIFT ANALYSIS")
    print("=" * 75)

    # 1. Cancellation rate by quarter
    print("\nCANCELLATION RATES")
    print(f"Q1: {q1[TARGET].mean():.4%}")
    print(f"Q2: {q2[TARGET].mean():.4%}")

    # 2. Numeric feature drift
    drift_rows = []

    for feature in NUMERIC:
        psi = calculate_psi(q1[feature], q2[feature])

        drift_rows.append({
            "feature": feature,
            "q1_mean": q1[feature].mean(),
            "q2_mean": q2[feature].mean(),
            "q1_missing_pct": q1[feature].isna().mean() * 100,
            "q2_missing_pct": q2[feature].isna().mean() * 100,
            "psi": psi,
        })

    drift_df = pd.DataFrame(drift_rows).sort_values(
        "psi", ascending=False
    )

    drift_df.to_csv(
        REPORT_DIR / "numeric_feature_drift.csv", index=False
    )

    print("\nTOP NUMERIC FEATURE DRIFT")
    print(drift_df.head(15).to_string(index=False))

    # 3. Cancellation rates by operational groups
    group_columns = [
        "month",
        "day_of_week",
        "Origin",
        "Dest",
    ]

    for column in group_columns:
        summary = (
            pd.concat([
                q1.assign(quarter="Q1"),
                q2.assign(quarter="Q2"),
            ])
            .groupby(["quarter", column], observed=True)
            .agg(
                flights=(TARGET, "size"),
                cancellations=(TARGET, "sum"),
                cancellation_rate=(TARGET, "mean"),
            )
            .reset_index()
        )

        summary.to_csv(
            REPORT_DIR / f"cancellation_by_{column}.csv",
            index=False,
        )

    # 4. Compare model score ranking on Q2
    model = joblib.load(MODEL_DIR / "lightgbm.joblib")

    probabilities = model.predict_proba(q2[FEATURES])[:, 1]

    scored = q2[[TARGET]].copy()
    scored["probability"] = probabilities

    scored["risk_decile"] = pd.qcut(
        scored["probability"].rank(method="first"),
        q=10,
        labels=False,
    ) + 1

    deciles = (
        scored.groupby("risk_decile")
        .agg(
            flights=(TARGET, "size"),
            cancellations=(TARGET, "sum"),
            cancellation_rate=(TARGET, "mean"),
            mean_predicted_probability=("probability", "mean"),
            min_probability=("probability", "min"),
            max_probability=("probability", "max"),
        )
        .reset_index()
    )

    deciles.to_csv(
        REPORT_DIR / "q2_lightgbm_risk_deciles.csv",
        index=False,
    )

    print("\nQ2 LIGHTGBM RISK DECILES")
    print(deciles.to_string(index=False))

    print("\nReports saved to:")
    print(REPORT_DIR.relative_to(ROOT))


if __name__ == "__main__":
    main()
