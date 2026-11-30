from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifact_metadata import build_metadata  # noqa: E402

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_classification"
REPORT_DIR = ROOT / "reports/level_3/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDel15"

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

CATEGORICAL_FEATURES = [
    "Origin",
    "Dest",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(quarter):
    path = DATA_DIR / f"delay_classification_{quarter}_2025.csv"

    df = pd.read_csv(path)

    required = FEATURES + [TARGET]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    return X, y


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models():
    return {
        "dummy": DummyClassifier(strategy="prior"),

        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),

        "decision_tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=100,
            class_weight="balanced",
            random_state=42,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=50,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),

        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


# ============================================================
# METRICS
# ============================================================

def evaluate_model(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "pr_auc": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
    }


# ============================================================
# TRAINING AND VALIDATION
# ============================================================

def main():
    print("=" * 65)
    print("AIRRECOVER AI — DELAY CLASSIFICATION")
    print("=" * 65)

    X_q1, y_q1 = load_dataset("q1")
    X_q2, y_q2 = load_dataset("q2")
    X_q3, y_q3 = load_dataset("q3")

    print(f"Q1 training records:   {len(X_q1):,}")
    print(f"Q2 validation records: {len(X_q2):,}")
    print(f"Q3 test records:       {len(X_q3):,}")

    results = []
    best_name = None
    best_score = -1

    print("\n========== MODEL COMPARISON ==========")

    for name, estimator in build_models().items():
        print(f"\nTraining: {name}")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])

        start = time.perf_counter()
        pipeline.fit(X_q1, y_q1)
        training_seconds = time.perf_counter() - start

        metrics = evaluate_model(pipeline, X_q2, y_q2)

        results.append({
            "model": name,
            "training_seconds": round(training_seconds, 2),
            **metrics,
        })

        print(
            f"PR-AUC: {metrics['pr_auc']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )

        if metrics["pr_auc"] > best_score:
            best_score = metrics["pr_auc"]
            best_name = name

    comparison = pd.DataFrame(results).sort_values(
        "pr_auc", ascending=False
    )

    comparison.to_csv(
        REPORT_DIR / "delay_classification_validation.csv",
        index=False,
    )

    print("\n========== VALIDATION RANKING ==========")
    print(comparison.to_string(index=False))

    print(f"\nSelected model: {best_name}")
    print(f"Validation PR-AUC: {best_score:.4f}")

    # ========================================================
    # FINAL TRAINING: Q1 + Q2
    # ========================================================

    print("\n========== FINAL MODEL TRAINING ==========")

    X_train = pd.concat([X_q1, X_q2], ignore_index=True)
    y_train = pd.concat([y_q1, y_q2], ignore_index=True)

    final_estimator = build_models()[best_name]

    final_pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", final_estimator),
    ])

    final_pipeline.fit(X_train, y_train)

    # ========================================================
    # FINAL TEST: Q3
    # ========================================================

    print("\n========== Q3 FINAL TEST ==========")

    test_metrics = evaluate_model(final_pipeline, X_q3, y_q3)

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    # ========================================================
    # SAVE ARTIFACTS
    # ========================================================

    model_path = MODEL_DIR / "best_delay_classifier.joblib"
    joblib.dump(final_pipeline, model_path)

    result_path = REPORT_DIR / "delay_classification_final_test.json"

    with open(result_path, "w") as file:
        json.dump({
            "selected_model": best_name,
            "validation_pr_auc": best_score,
            "q3_test_metrics": test_metrics,
            "training_records": len(X_train),
            "test_records": len(X_q3),
        }, file, indent=4)

    # This artifact previously had no feature_schema.json / metadata file
    # at all (unlike the regression and cancellation artifacts), so
    # inference.py had to recover its feature list from sklearn's
    # feature_names_in_ instead of a documented schema, and there was no
    # recorded training period, seed, or library versions. This is NOT
    # the threshold-validated artifact -- see
    # build_calibrated_delay_classifier.py for that; this file documents
    # the raw/uncalibrated model that is used as a fallback when no
    # calibrated artifact is present.
    metadata = build_metadata(
        root=ROOT,
        model_name=best_name,
        target=TARGET,
        training_script="src/ml/train_delay_classifier.py",
        training_period="Q1+Q2 2025 (full)",
        validation_period="Q2 2025 (used only for model-family selection)",
        evaluation_period="Q3 2025 (retrospective final test)",
        selected_configuration={"classifier": best_name},
        validation_metrics={
            "q2_model_comparison": results,
            "q3_final_test": test_metrics,
        },
        random_seed=42,
        calibration_method=None,
        selected_threshold=None,
        threshold_selection_basis=(
            "None: this artifact is uncalibrated and has no validated "
            "operating threshold. Do not hardcode a threshold against "
            "its raw probabilities -- use "
            "build_calibrated_delay_classifier.py's output instead."
        ),
        extra_notes=(
            "Deployed as a fallback by inference.py only when "
            "models/delay_classification/calibrated_delay_classifier.joblib "
            "is not present."
        ),
    )
    schema_path = MODEL_DIR / "feature_schema.json"
    with open(schema_path, "w") as f:
        json.dump(
            {
                "model_name": best_name,
                "target": TARGET,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "all_features": FEATURES,
                **metadata,
            },
            f,
            indent=2,
            default=str,
        )

    print("\n========== SAVED ARTIFACTS ==========")
    print(f"Model: {model_path}")
    print(f"Validation comparison: {REPORT_DIR / 'delay_classification_validation.csv'}")
    print(f"Final test metrics: {result_path}")
    print(f"Feature schema / metadata: {schema_path}")

    print("\nDelay classification training completed.")


if __name__ == "__main__":
    main()
