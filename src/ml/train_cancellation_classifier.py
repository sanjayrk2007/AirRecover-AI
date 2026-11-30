from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/cancellation_classification/baselines"
REPORT_DIR = ROOT / "reports/level_3/cancellation_model_comparison"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Cancelled"

NUMERIC_FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "dep_hour_sin",
    "dep_hour_cos",
    "arr_hour_sin",
    "arr_hour_cos",
    "scheduled_duration",
    "distance",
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

CATEGORICAL_FEATURES = ["Origin", "Dest"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_dataset(quarter):
    path = DATA_DIR / f"cancellation_{quarter}_2025.csv"
    df = pd.read_csv(path)

    missing_columns = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"{quarter}: Missing required columns: {sorted(missing_columns)}"
        )

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    if y.isna().any():
        raise ValueError(f"{quarter}: Missing target values detected.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError(f"{quarter}: Target must contain only 0 and 1.")

    return X, y


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=1.0,
    )


def build_models():
    return {
        "lightgbm": LGBMClassifier(
            objective="binary",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=50,
            class_weight=None,
            random_state=42,
            n_jobs=-1,
        ),

        "logistic_regression": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        ),
    }


def evaluate_model(name, model, X_val, y_val, train_time):
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "model": name,
        "pr_auc": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "brier_score": brier_score_loss(y_val, probabilities),
        "log_loss": log_loss(y_val, probabilities),
        "precision_at_05": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall_at_05": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1_at_05": f1_score(
            y_val, predictions, zero_division=0
        ),
        "predicted_positive_rate": predictions.mean(),
        "mean_predicted_probability": probabilities.mean(),
        "training_time_seconds": train_time,
    }


def main():
    print("=" * 72)
    print("AIRRECOVER AI — CANCELLATION CLASSIFICATION BASELINES")
    print("=" * 72)

    X_train, y_train = load_dataset("q1")
    X_val, y_val = load_dataset("q2")

    print(f"\nQ1 training records:   {len(X_train):,}")
    print(f"Q2 validation records: {len(X_val):,}")
    print(f"Q1 cancellation rate:  {y_train.mean():.4%}")
    print(f"Q2 cancellation rate:  {y_val.mean():.4%}")

    print(f"\nNumeric features:      {len(NUMERIC_FEATURES)}")
    print(f"Categorical features:  {len(CATEGORICAL_FEATURES)}")
    print(f"Total features:        {len(FEATURES)}")

    results = []

    for name, classifier in build_models().items():
        print(f"\n{'-' * 65}")
        print(f"Training: {name}")
        print("-" * 65)

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ])

        start = time.time()
        pipeline.fit(X_train, y_train)
        train_time = time.time() - start

        metrics = evaluate_model(
            name, pipeline, X_val, y_val, train_time
        )
        results.append(metrics)

        print(f"PR-AUC:       {metrics['pr_auc']:.5f}")
        print(f"ROC-AUC:      {metrics['roc_auc']:.5f}")
        print(f"Brier score:  {metrics['brier_score']:.5f}")
        print(f"Precision:    {metrics['precision_at_05']:.5f}")
        print(f"Recall:       {metrics['recall_at_05']:.5f}")
        print(f"F1:           {metrics['f1_at_05']:.5f}")
        print(f"Train time:   {train_time:.2f}s")

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)
        print(f"Saved: {model_path.relative_to(ROOT)}")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="pr_auc", ascending=False
    )

    output_path = REPORT_DIR / "baseline_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 72)
    print("BASELINE COMPARISON — RANKED BY PR-AUC")
    print("=" * 72)

    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path.relative_to(ROOT)}")
    print("\nBaseline experiment completed.")


if __name__ == "__main__":
    main()
