
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/error_analysis"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDel15"

NUMERIC_FEATURES = [
    "day_of_week", "day_of_month", "month", "is_weekend",
    "dep_hour_sin", "dep_hour_cos",
    "arr_hour_sin", "arr_hour_cos",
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


def load_data(quarter):
    df = pd.read_csv(
        DATA_DIR / f"delay_classification_{quarter}_2025.csv"
    )

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    return df, X, y


def build_model():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=50,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def segment_metrics(df, group_columns, min_flights=200):
    rows = []

    for group_key, group in df.groupby(group_columns, dropna=False):
        if len(group) < min_flights:
            continue

        actual = group["actual"].to_numpy()
        predicted = group["predicted"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).ravel()

        key_values = (
            group_key if isinstance(group_key, tuple) else (group_key,)
        )

        row = dict(zip(group_columns, key_values))

        row.update({
            "flights": len(group),
            "actual_delays": int(actual.sum()),
            "predicted_delays": int(predicted.sum()),
            "true_positive": int(tp),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_negative": int(tn),
            "precision": precision_score(
                actual, predicted, zero_division=0
            ),
            "recall": recall_score(
                actual, predicted, zero_division=0
            ),
            "false_positive_rate": (
                fp / (fp + tn) if (fp + tn) else 0
            ),
            "error_rate": (fp + fn) / len(group),
        })

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("Loading Q1 and Q2 datasets...")

    _, X_train, y_train = load_data("q1")
    q2_df, X_valid, y_valid = load_data("q2")

    print(f"Q1 training records: {len(X_train):,}")
    print(f"Q2 validation records: {len(X_valid):,}")

    print("\nTraining Random Forest on Q1...")
    model = build_model()
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_valid)[:, 1]
    threshold = 0.50
    predictions = (probabilities >= threshold).astype(int)

    results = q2_df[
        ["FlightDate", "Origin", "Dest", "CRSDepTime", TARGET]
    ].copy()

    results = results.rename(columns={TARGET: "actual"})
    results["predicted_probability"] = probabilities
    results["predicted"] = predictions

    results["error_type"] = np.select(
        [
            (results["actual"] == 0) & (results["predicted"] == 1),
            (results["actual"] == 1) & (results["predicted"] == 0),
        ],
        ["false_positive", "false_negative"],
        default="correct",
    )

    results.to_csv(
        REPORT_DIR / "all_q2_predictions.csv", index=False
    )

    print("\nOVERALL PERFORMANCE")
    print(f"PR-AUC: {average_precision_score(y_valid, probabilities):.4f}")
    print(f"Precision: {precision_score(y_valid, predictions):.4f}")
    print(f"Recall: {recall_score(y_valid, predictions):.4f}")
    print(f"F1: {f1_score(y_valid, predictions):.4f}")

    # Airport performance
    airport = segment_metrics(results, ["Origin"])
    if not airport.empty:
        airport = airport.sort_values(
            "error_rate", ascending=False
        )
        airport.to_csv(
            REPORT_DIR / "airport_performance.csv", index=False
        )

    # Route performance
    routes = segment_metrics(results, ["Origin", "Dest"])
    if not routes.empty:
        routes = routes.sort_values(
            "error_rate", ascending=False
        )
        routes.to_csv(
            REPORT_DIR / "route_performance.csv", index=False
        )

    # Departure-hour performance
    crs_time = pd.to_numeric(results["CRSDepTime"], errors="coerce")

    hours = (
        (crs_time // 100).where(
            (crs_time >= 0) & (crs_time <= 2359)
        )
    )

    results["departure_hour"] = hours
    results.loc[
        (results["departure_hour"] > 23), "departure_hour"
    ] = np.nan

    hourly = segment_metrics(
        results.dropna(subset=["departure_hour"]),
        ["departure_hour"],
        min_flights=200,
    )

    if not hourly.empty:
        hourly = hourly.sort_values("departure_hour")
        hourly.to_csv(
            REPORT_DIR / "departure_hour_performance.csv",
            index=False,
        )

    # Probability distribution
    probability_summary = pd.DataFrame({
        "statistic": [
            "min", "p10", "p25", "median",
            "p75", "p90", "max",
        ],
        "probability": np.quantile(
            probabilities,
            [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1],
        ),
    })

    probability_summary.to_csv(
        REPORT_DIR / "prediction_distribution.csv",
        index=False,
    )

    print("\nPROBABILITY DISTRIBUTION")
    print(probability_summary.to_string(index=False))

    print("\nTOP 10 AIRPORTS BY ERROR RATE")
    if not airport.empty:
        print(
            airport.head(10).to_string(index=False)
        )

    print("\nTOP 10 ROUTES BY ERROR RATE")
    if not routes.empty:
        print(
            routes.head(10).to_string(index=False)
        )

    print("\nDEPARTURE-HOUR PERFORMANCE")
    if not hourly.empty:
        print(hourly.to_string(index=False))

    print("\nAnalysis saved to:", REPORT_DIR)


if __name__ == "__main__":
    main()
