
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/cancellation_classification/baselines"

NUMERIC_FEATURES = [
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

CATEGORICAL_FEATURES = ["Origin", "Dest"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "Cancelled"


def load_data(quarter):
    df = pd.read_csv(DATA_DIR / f"cancellation_{quarter}_2025.csv")
    return df[FEATURES], df[TARGET].astype(int)


def main():
    datasets = {
        "Q1_train": load_data("q1"),
        "Q2_validation": load_data("q2"),
    }

    for model_name in [
        "lightgbm",
        "random_forest",
        "logistic_regression",
    ]:
        model = joblib.load(MODEL_DIR / f"{model_name}.joblib")

        print("\n" + "=" * 75)
        print(model_name.upper())
        print("=" * 75)

        for dataset_name, (X, y) in datasets.items():
            probabilities = model.predict_proba(X)[:, 1]

            print(f"\n{dataset_name}")
            print(f"Actual cancellation rate: {y.mean():.5%}")
            print(
                f"PR-AUC: {average_precision_score(y, probabilities):.5f}"
            )
            print(
                f"ROC-AUC: {roc_auc_score(y, probabilities):.5f}"
            )

            quantiles = np.quantile(
                probabilities,
                [0, 0.50, 0.90, 0.95, 0.99, 0.999, 1.0],
            )

            print("Probability quantiles:")
            for q, value in zip(
                ["Min", "P50", "P90", "P95", "P99", "P99.9", "Max"],
                quantiles,
            ):
                print(f"  {q:6}: {value:.5f}")

            print("Top-risk flight analysis:")

            for fraction in [0.01, 0.02, 0.05, 0.10]:
                count = max(1, int(np.ceil(len(y) * fraction)))
                indices = np.argsort(probabilities)[-count:]

                selected_y = y.iloc[indices]
                true_positives = int(selected_y.sum())

                precision = true_positives / count
                recall = true_positives / int(y.sum())

                print(
                    f"  Top {fraction:>4.0%}: "
                    f"flights={count:,}, "
                    f"precision={precision:.4f}, "
                    f"recall={recall:.4f}, "
                    f"cancellations_found={true_positives}"
                )


if __name__ == "__main__":
    main()
