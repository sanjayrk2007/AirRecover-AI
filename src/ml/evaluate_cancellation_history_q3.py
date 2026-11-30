from pathlib import Path
import time
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[2]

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


def load_quarter(quarter):
    path = HISTORY_DIR / f"cancellation_{quarter}_with_history.csv"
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


def calculate_top_k_metrics(y_true, probabilities, fraction):
    top_count = max(1, int(len(y_true) * fraction))
    top_indices = probabilities.argsort()[-top_count:]

    selected_labels = y_true.iloc[top_indices]

    precision = selected_labels.mean()
    capture = selected_labels.sum() / y_true.sum()

    return precision, capture


def evaluate_model(name, train, test, numeric_features):
    feature_columns = numeric_features + CATEGORICAL

    X_train = train[feature_columns]
    y_train = train[TARGET].astype(int)

    X_test = test[feature_columns]
    y_test = test[TARGET].astype(int)

    model = build_model(numeric_features)

    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    probabilities = model.predict_proba(X_test)[:, 1]

    top_5_precision, top_5_capture = calculate_top_k_metrics(
        y_test, probabilities, 0.05
    )

    top_10_precision, top_10_capture = calculate_top_k_metrics(
        y_test, probabilities, 0.10
    )

    return {
        "model": name,
        "pr_auc": average_precision_score(y_test, probabilities),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "brier_score": brier_score_loss(y_test, probabilities),
        "log_loss": log_loss(y_test, probabilities),
        "top_5pct_precision": top_5_precision,
        "top_5pct_cancellation_capture": top_5_capture,
        "top_10pct_precision": top_10_precision,
        "top_10pct_cancellation_capture": top_10_capture,
        "mean_predicted_probability": probabilities.mean(),
        "training_seconds": training_seconds,
    }


def main():
    q1 = load_quarter("q1")
    q2 = load_quarter("q2")
    q3 = load_quarter("q3")

    train = pd.concat([q1, q2], ignore_index=True)
    test = q3.copy()

    if train[TARGET].isna().any() or test[TARGET].isna().any():
        raise ValueError("Missing cancellation labels detected.")

    if train[TARGET].nunique() != 2 or test[TARGET].nunique() != 2:
        raise ValueError("Both classes must be present in train and test.")

    baseline_features = BASE_NUMERIC
    enhanced_features = BASE_NUMERIC + CANCELLATION_FEATURES

    print("=" * 65)
    print("CANCELLATION HISTORY — Q3 TEMPORAL EVALUATION")
    print("=" * 65)

    print(f"Q1 + Q2 training records: {len(train):,}")
    print(f"Q3 test records: {len(test):,}")
    print(f"Training cancellation rate: {train[TARGET].mean():.4%}")
    print(f"Q3 cancellation rate: {test[TARGET].mean():.4%}")

    results = []

    print("\nTraining baseline model...")
    results.append(
        evaluate_model(
            "baseline",
            train,
            test,
            baseline_features,
        )
    )

    print("\nTraining enhanced model...")
    results.append(
        evaluate_model(
            "with_cancellation_history",
            train,
            test,
            enhanced_features,
        )
    )

    results_df = pd.DataFrame(results)

    print("\nQ3 CANCELLATION MODEL COMPARISON")
    print(results_df.to_string(index=False))

    output = REPORT_DIR / "cancellation_history_q3_comparison.csv"
    results_df.to_csv(output, index=False)

    print(f"\nSaved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
