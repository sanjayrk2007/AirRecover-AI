from pathlib import Path
import time
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
HISTORY_DIR = ROOT / "reports/level_3/cancellation_history"
REPORT_DIR = ROOT / "reports/level_3/cancellation_model_comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Cancelled"
CATEGORICAL = ["Origin", "Dest"]

BASE_NUMERIC = [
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

CANCELLATION_FEATURES = [
    "origin_cancel_rate_7d",
    "origin_cancel_rate_28d",
    "route_cancel_rate_7d",
    "route_cancel_rate_28d",
]


def load_data(quarter, enhanced):
    if enhanced:
        path = HISTORY_DIR / f"cancellation_{quarter}_with_history.csv"
    else:
        path = DATA_DIR / f"cancellation_{quarter}_2025.csv"

    return pd.read_csv(path)


def build_model(numeric_features):
    preprocessor = ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                )),
            ]),
            CATEGORICAL,
        ),
    ])

    classifier = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def evaluate(name, train, validation, numeric_features):
    X_train = train[numeric_features + CATEGORICAL]
    y_train = train[TARGET].astype(int)

    X_val = validation[numeric_features + CATEGORICAL]
    y_val = validation[TARGET].astype(int)

    model = build_model(numeric_features)

    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    probabilities = model.predict_proba(X_val)[:, 1]

    # Operational ranking metric: top 10% highest-risk flights.
    top_count = max(1, int(len(validation) * 0.10))
    top_indices = probabilities.argsort()[-top_count:]

    top_precision = y_val.iloc[top_indices].mean()
    cancellation_capture = (
        y_val.iloc[top_indices].sum() / y_val.sum()
    )

    return {
        "model": name,
        "pr_auc": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "top_10pct_precision": top_precision,
        "top_10pct_cancellation_capture": cancellation_capture,
        "mean_predicted_probability": probabilities.mean(),
        "training_seconds": training_seconds,
    }


def main():
    train = load_data("q1", enhanced=True)
    validation = load_data("q2", enhanced=True)

    baseline_features = BASE_NUMERIC
    enhanced_features = BASE_NUMERIC + CANCELLATION_FEATURES

    print(f"Q1 training records: {len(train):,}")
    print(f"Q2 validation records: {len(validation):,}")
    print(
        f"Q1 cancellation rate: "
        f"{train[TARGET].mean():.4%}"
    )
    print(
        f"Q2 cancellation rate: "
        f"{validation[TARGET].mean():.4%}"
    )

    results = []

    print("\nTraining baseline model...")
    results.append(
        evaluate(
            "baseline",
            train,
            validation,
            baseline_features,
        )
    )

    print("\nTraining enhanced model...")
    results.append(
        evaluate(
            "with_cancellation_history",
            train,
            validation,
            enhanced_features,
        )
    )

    results_df = pd.DataFrame(results)

    print("\nCANCELLATION HISTORY ABLATION")
    print(results_df.to_string(index=False))

    output = REPORT_DIR / "cancellation_history_ablation.csv"
    results_df.to_csv(output, index=False)

    print(f"\nSaved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
