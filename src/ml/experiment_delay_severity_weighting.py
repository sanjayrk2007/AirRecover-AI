from pathlib import Path
import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_severity"
REPORT_DIR = ROOT / "reports/level_3/delay_severity/weighting_experiments"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDelayMinutes"
RANDOM_STATE = 42

CLASS_IDS = [0, 1, 2, 3, 4]
CLASS_NAMES = ["0-14", "15-29", "30-59", "60-119", "120+"]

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

# Each exponent controls how strongly minority classes are emphasized.
# 0.0 = no balancing, 0.5 = soft balancing, 1.0 = inverse-frequency.
CONFIGS = [
    {"name": "baseline", "sampling_alpha": 0.0, "loss_alpha": 0.0},
    {"name": "soft_class_weights", "sampling_alpha": 0.0, "loss_alpha": 0.5},
    {"name": "balanced_class_weights", "sampling_alpha": 0.0, "loss_alpha": 1.0},
    {"name": "soft_weighted_sampling", "sampling_alpha": 0.5, "loss_alpha": 0.0},
    {"name": "balanced_weighted_sampling", "sampling_alpha": 1.0, "loss_alpha": 0.0},
    {"name": "soft_sampling_soft_weights", "sampling_alpha": 0.5, "loss_alpha": 0.5},
    {"name": "soft_sampling_balanced_weights", "sampling_alpha": 0.5, "loss_alpha": 1.0},
    {"name": "balanced_sampling_soft_weights", "sampling_alpha": 1.0, "loss_alpha": 0.5},
    {"name": "balanced_sampling_balanced_weights", "sampling_alpha": 1.0, "loss_alpha": 1.0},
]


def load_dataset(quarter):
    path = DATA_DIR / f"delay_regression_{quarter}_2025.csv"
    df = pd.read_csv(path)

    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    target = pd.to_numeric(df[TARGET], errors="coerce")

    if target.isna().any() or (target < 0).any():
        raise ValueError(f"Invalid target values in {path.name}")

    y = pd.cut(
        target,
        bins=[-np.inf, 15, 30, 60, 120, np.inf],
        labels=CLASS_IDS,
        right=False,
    ).astype(int)

    return df[FEATURES].copy(), y


def build_pipeline():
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

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = lgb.LGBMClassifier(
        objective="multiclass",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        verbosity=-1,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def class_factors(y, alpha):
    """Return normalized inverse-frequency class factors."""
    counts = y.value_counts().reindex(CLASS_IDS, fill_value=0)

    if (counts == 0).any():
        raise ValueError("A training split is missing one or more classes.")

    factors = (len(y) / (len(CLASS_IDS) * counts)) ** alpha
    factors = factors / np.average(
        factors,
        weights=counts,
    )

    return factors.to_dict()


def row_weights(y, alpha):
    if alpha == 0:
        return np.ones(len(y), dtype=float)

    factors = class_factors(y, alpha)
    weights = y.map(factors).to_numpy(dtype=float)

    return weights


def prepare_training_data(X, y, sampling_alpha, loss_alpha):
    """
    Resample training rows with replacement according to class frequency.
    Return optional per-row loss weights for the sampled training data.
    """
    if sampling_alpha > 0:
        probabilities = row_weights(y, sampling_alpha)
        probabilities = probabilities / probabilities.sum()

        rng = np.random.default_rng(RANDOM_STATE)
        indices = rng.choice(
            len(y),
            size=len(y),
            replace=True,
            p=probabilities,
        )

        X_train = X.iloc[indices].reset_index(drop=True)
        y_train = y.iloc[indices].reset_index(drop=True)
    else:
        X_train = X
        y_train = y

    weights = None
    if loss_alpha > 0:
        weights = row_weights(y_train, loss_alpha)

    return X_train, y_train, weights


def evaluate(model, X, y, split, config_name):
    predictions = model.predict(X)

    report = classification_report(
        y,
        predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    per_class = []

    for class_name in CLASS_NAMES:
        values = report[class_name]
        per_class.append({
            "config": config_name,
            "split": split,
            "class": class_name,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1-score"],
            "support": values["support"],
        })

    severe_precision = (
        report["60-119"]["precision"] + report["120+"]["precision"]
    ) / 2

    severe_recall = (
        report["60-119"]["recall"] + report["120+"]["recall"]
    ) / 2

    metrics = {
        "config": config_name,
        "split": split,
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y, predictions, average="weighted", zero_division=0
        ),
        "severe_precision_mean": severe_precision,
        "severe_recall_mean": severe_recall,
        "60_119_precision": report["60-119"]["precision"],
        "60_119_recall": report["60-119"]["recall"],
        "120_plus_precision": report["120+"]["precision"],
        "120_plus_recall": report["120+"]["recall"],
    }

    matrix = confusion_matrix(y, predictions, labels=CLASS_IDS)

    confusion = pd.DataFrame(
        matrix,
        index=[f"actual_{name}" for name in CLASS_NAMES],
        columns=[f"predicted_{name}" for name in CLASS_NAMES],
    )

    return metrics, pd.DataFrame(per_class), confusion


def train_configuration(config, X_train, y_train, X_eval, y_eval):
    X_fit, y_fit, sample_weights = prepare_training_data(
        X_train,
        y_train,
        config["sampling_alpha"],
        config["loss_alpha"],
    )

    pipeline = build_pipeline()

    start = time.perf_counter()

    fit_kwargs = {}
    if sample_weights is not None:
        fit_kwargs["model__sample_weight"] = sample_weights

    pipeline.fit(X_fit, y_fit, **fit_kwargs)

    training_seconds = time.perf_counter() - start

    metrics, per_class, confusion = evaluate(
        pipeline,
        X_eval,
        y_eval,
        "Q2_validation",
        config["name"],
    )

    metrics.update({
        "sampling_alpha": config["sampling_alpha"],
        "loss_alpha": config["loss_alpha"],
        "training_seconds": round(training_seconds, 2),
    })

    print(
        f"{config['name']:<42} "
        f"Macro F1={metrics['macro_f1']:.4f} | "
        f"Severe P={metrics['severe_precision_mean']:.4f} | "
        f"Severe R={metrics['severe_recall_mean']:.4f} | "
        f"Time={training_seconds:.1f}s"
    )

    return pipeline, metrics, per_class, confusion


def main():
    print("=" * 85)
    print("AIRRECOVER AI — DELAY SEVERITY WEIGHTING EXPERIMENTS")
    print("=" * 85)

    X_q1, y_q1 = load_dataset("q1")
    X_q2, y_q2 = load_dataset("q2")
    X_q3, y_q3 = load_dataset("q3")

    print("\nTraining distribution (Q1):")
    print(y_q1.value_counts(normalize=True).sort_index().round(4))

    print("\nValidation distribution (Q2):")
    print(y_q2.value_counts(normalize=True).sort_index().round(4))

    print("\nRunning nine configurations...\n")

    all_metrics = []
    all_per_class = []

    for config in CONFIGS:
        _, metrics, per_class, confusion = train_configuration(
            config,
            X_q1,
            y_q1,
            X_q2,
            y_q2,
        )

        all_metrics.append(metrics)
        all_per_class.append(per_class)

        confusion.to_csv(
            REPORT_DIR / f"{config['name']}_q2_confusion.csv"
        )

        per_class.to_csv(
            REPORT_DIR / f"{config['name']}_q2_per_class.csv",
            index=False,
        )

    results = pd.DataFrame(all_metrics).sort_values(
        ["macro_f1", "severe_recall_mean"],
        ascending=False,
    )

    results.to_csv(
        REPORT_DIR / "q2_configuration_comparison.csv",
        index=False,
    )

    per_class_results = pd.concat(all_per_class, ignore_index=True)
    per_class_results.to_csv(
        REPORT_DIR / "q2_all_per_class_metrics.csv",
        index=False,
    )

    print("\n========== Q2 CONFIGURATION RANKING ==========")
    print(results.to_string(index=False))

    # Select using Q2 macro F1 only.
    best_row = results.iloc[0]
    best_config = next(
        config for config in CONFIGS
        if config["name"] == best_row["config"]
    )

    print(f"\nSelected configuration: {best_config['name']}")
    print("Selection criterion: Q2 macro F1")

    # Retrain the selected configuration on Q1 + Q2.
    print("\n========== FINAL TRAINING: Q1 + Q2 ==========")

    X_train = pd.concat([X_q1, X_q2], ignore_index=True)
    y_train = pd.concat([y_q1, y_q2], ignore_index=True)

    X_fit, y_fit, sample_weights = prepare_training_data(
        X_train,
        y_train,
        best_config["sampling_alpha"],
        best_config["loss_alpha"],
    )

    final_model = build_pipeline()

    start = time.perf_counter()

    fit_kwargs = {}
    if sample_weights is not None:
        fit_kwargs["model__sample_weight"] = sample_weights

    final_model.fit(X_fit, y_fit, **fit_kwargs)

    final_training_seconds = time.perf_counter() - start

    # Retrospective Q3 evaluation. Q3 is not an untouched holdout.
    q3_metrics, q3_per_class, q3_confusion = evaluate(
        final_model,
        X_q3,
        y_q3,
        "Q3_retrospective",
        best_config["name"],
    )

    q3_metrics.update({
        "sampling_alpha": best_config["sampling_alpha"],
        "loss_alpha": best_config["loss_alpha"],
        "training_seconds": round(final_training_seconds, 2),
    })

    print("\n========== Q3 RETROSPECTIVE RESULTS ==========")
    print(json.dumps(q3_metrics, indent=4))
    print("\nPer-class metrics:")
    print(q3_per_class.round(4).to_string(index=False))
    print("\nConfusion matrix:")
    print(q3_confusion.to_string())

    # Save selected model and metadata.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "best_delay_severity_classifier.joblib"
    joblib.dump(final_model, model_path)

    metadata = {
        "model_type": "multiclass_delay_severity_classifier",
        "model_name": "LightGBM",
        "selected_configuration": best_config,
        "selection_metric": "Q2 macro F1",
        "q2_metrics": best_row.to_dict(),
        "q3_metrics": q3_metrics,
        "classes": {
            "0": "0-14",
            "1": "15-29",
            "2": "30-59",
            "3": "60-119",
            "4": "120+",
        },
        "training_period": "Q1 + Q2 2025",
        "evaluation_period": "Q3 2025 retrospective",
        "note": (
            "Q3 was previously inspected and is not an untouched holdout. "
            "The model was selected using Q2 macro F1."
        ),
    }

    with open(REPORT_DIR / "selected_model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4, default=float)

    q3_per_class.to_csv(
        REPORT_DIR / "selected_q3_per_class.csv",
        index=False,
    )
    q3_confusion.to_csv(
        REPORT_DIR / "selected_q3_confusion.csv"
    )

    print("\nSaved model:", model_path)
    print("Saved reports:", REPORT_DIR)


if __name__ == "__main__":
    main()
