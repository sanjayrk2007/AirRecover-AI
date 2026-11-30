from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_severity"
REPORT_DIR = ROOT / "reports/level_3/delay_severity"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDelayMinutes"

CLASS_NAMES = [
    "0-14",
    "15-29",
    "30-59",
    "60-119",
    "120+",
]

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

CLASS_IDS = [0, 1, 2, 3, 4]


def load_dataset(quarter):
    path = DATA_DIR / f"delay_regression_{quarter}_2025.csv"
    df = pd.read_csv(path)

    required = FEATURES + [TARGET]
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    target = pd.to_numeric(df[TARGET], errors="coerce")

    if target.isna().any():
        raise ValueError(f"{path.name} contains missing severity targets.")

    if (target < 0).any():
        raise ValueError(f"{path.name} contains negative delay targets.")

    # 0: 0-14, 1: 15-29, 2: 30-59, 3: 60-119, 4: 120+
    y = pd.cut(
        target,
        bins=[-np.inf, 15, 30, 60, 120, np.inf],
        labels=CLASS_IDS,
        right=False,
    ).astype(int)

    return df[FEATURES].copy(), y


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def build_models():
    return {
        "dummy": DummyClassifier(strategy="prior"),

        "logistic_regression": LogisticRegression(
            max_iter=1000,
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

        "lightgbm": LGBMClassifier(
            objective="multiclass",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            class_weight="balanced",
            verbosity=-1,
            n_jobs=-1,
            random_state=42,
        ),
    }


def build_pipeline(estimator):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", estimator),
    ])


def evaluate_model(model, X, y, split_name):
    predictions = model.predict(X)

    report = classification_report(
        y,
        predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    severe_recall = (
        report["60-119"]["recall"] + report["120+"]["recall"]
    ) / 2

    metrics = {
        "split": split_name,
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, predictions, average="weighted", zero_division=0
        ),
        "severe_recall_mean": severe_recall,
        "60_119_recall": report["60-119"]["recall"],
        "120_plus_recall": report["120+"]["recall"],
    }

    per_class = []

    for class_name in CLASS_NAMES:
        values = report[class_name]
        per_class.append({
            "class": class_name,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1-score"],
            "support": values["support"],
        })

    matrix = confusion_matrix(
        y, predictions, labels=CLASS_IDS
    )

    return metrics, pd.DataFrame(per_class), pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )


def main():
    print("=" * 72)
    print("AIRRECOVER AI — DELAY SEVERITY CLASSIFICATION")
    print("=" * 72)

    X_q1, y_q1 = load_dataset("q1")
    X_q2, y_q2 = load_dataset("q2")
    X_q3, y_q3 = load_dataset("q3")

    for name, y in [
        ("Q1", y_q1),
        ("Q2", y_q2),
        ("Q3", y_q3),
    ]:
        print(f"\n{name} distribution:")
        print(
            y.value_counts(normalize=True)
            .sort_index()
            .mul(100)
            .round(2)
            .to_string()
        )

    print("\n========== Q1 TRAINING / Q2 VALIDATION ==========")

    validation_results = []
    best_name = None
    best_score = -1.0

    for name, estimator in build_models().items():
        print(f"\nTraining {name}...")

        pipeline = build_pipeline(estimator)

        start = time.perf_counter()
        pipeline.fit(X_q1, y_q1)
        training_seconds = time.perf_counter() - start

        metrics, _, _ = evaluate_model(
            pipeline, X_q2, y_q2, "Q2_validation"
        )

        metrics["model"] = name
        metrics["training_seconds"] = round(training_seconds, 2)
        validation_results.append(metrics)

        print(
            f"Macro F1={metrics['macro_f1']:.4f} | "
            f"Weighted F1={metrics['weighted_f1']:.4f} | "
            f"Severe recall={metrics['severe_recall_mean']:.4f}"
        )

        if name != "dummy" and metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_name = name

        del pipeline

    validation_df = pd.DataFrame(validation_results).sort_values(
        "macro_f1", ascending=False
    )

    validation_path = REPORT_DIR / "severity_validation_comparison.csv"
    validation_df.to_csv(validation_path, index=False)

    print("\nValidation ranking:")
    print(validation_df.to_string(index=False))

    if best_name is None:
        raise RuntimeError("No non-dummy severity model was selected.")

    print(f"\nSelected using Q2 macro F1: {best_name}")

    # Final fit on Q1 + Q2.
    print("\n========== FINAL TRAINING: Q1 + Q2 ==========")

    X_train = pd.concat([X_q1, X_q2], ignore_index=True)
    y_train = pd.concat([y_q1, y_q2], ignore_index=True)

    final_model = build_pipeline(build_models()[best_name])

    start = time.perf_counter()
    final_model.fit(X_train, y_train)
    final_training_seconds = time.perf_counter() - start

    # Q3 is retrospective because it has already been inspected.
    print("\n========== RETROSPECTIVE Q3 EVALUATION ==========")

    q3_metrics, q3_per_class, q3_confusion = evaluate_model(
        final_model, X_q3, y_q3, "Q3_retrospective"
    )

    q3_metrics["model"] = best_name
    q3_metrics["training_seconds"] = round(
        final_training_seconds, 2
    )

    print("\nQ3 metrics:")
    for metric, value in q3_metrics.items():
        print(f"{metric}: {value}")

    print("\nQ3 per-class metrics:")
    print(q3_per_class.round(4).to_string(index=False))

    print("\nQ3 confusion matrix:")
    print(q3_confusion.to_string())

    # Save artifacts.
    model_path = MODEL_DIR / "best_delay_severity_classifier.joblib"
    joblib.dump(final_model, model_path)

    schema = {
        "model_type": "multiclass_delay_severity_classifier",
        "model_name": best_name,
        "target": TARGET,
        "classes": {
            "0": "0-14",
            "1": "15-29",
            "2": "30-59",
            "3": "60-119",
            "4": "120+",
        },
        "bin_edges": [
            "(-inf, 15)",
            "[15, 30)",
            "[30, 60)",
            "[60, 120)",
            "[120, inf)",
        ],
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": FEATURES,
        "selection_metric": "Q2 macro F1",
        "training_period": "Q1 + Q2 2025",
        "evaluation_period": "Q3 2025 retrospective",
    }

    with open(MODEL_DIR / "feature_schema.json", "w") as f:
        json.dump(schema, f, indent=4)

    q3_per_class.to_csv(
        REPORT_DIR / "severity_q3_per_class.csv", index=False
    )
    q3_confusion.to_csv(
        REPORT_DIR / "severity_q3_confusion_matrix.csv"
    )

    with open(REPORT_DIR / "severity_q3_metrics.json", "w") as f:
        json.dump(q3_metrics, f, indent=4)

    print("\n========== SAVED ==========")
    print("Model:", model_path)
    print("Schema:", MODEL_DIR / "feature_schema.json")
    print("Validation:", validation_path)
    print("Q3 metrics:", REPORT_DIR / "severity_q3_metrics.json")
    print("Q3 per-class:", REPORT_DIR / "severity_q3_per_class.csv")
    print("Q3 confusion:", REPORT_DIR / "severity_q3_confusion_matrix.csv")


if __name__ == "__main__":
    main()
