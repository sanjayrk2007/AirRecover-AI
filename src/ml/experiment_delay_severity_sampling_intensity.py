from pathlib import Path
import json
import time
import warnings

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
REPORT_DIR = (
    ROOT
    / "reports/level_3/delay_severity/sampling_intensity_experiments"
)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "DepDelayMinutes"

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

SAMPLING_EXPONENTS = [0.0, 0.25, 0.50, 0.75, 1.0]
LOSS_EXPONENTS = [0.0, 0.50, 1.0]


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


def get_class_factors(y, alpha):
    """
    Inverse-frequency factors raised to alpha.

    alpha=0.0: equal factors
    alpha=0.5: square-root inverse-frequency
    alpha=1.0: full inverse-frequency

    Factors are normalized to have a sample-weighted mean of 1.
    """
    counts = y.value_counts().reindex(CLASS_IDS, fill_value=0)

    if (counts == 0).any():
        raise ValueError("Training data is missing a severity class.")

    factors = (
        len(y) / (len(CLASS_IDS) * counts)
    ) ** alpha

    normalization = np.average(
        factors.to_numpy(),
        weights=counts.to_numpy(),
    )

    factors = factors / normalization
    return factors.to_dict()


def get_row_weights(y, alpha):
    if alpha == 0:
        return np.ones(len(y), dtype=float)

    factors = get_class_factors(y, alpha)
    return y.map(factors).to_numpy(dtype=float)


def prepare_training_data(X, y, sampling_alpha, loss_alpha):
    """
    Weighted resampling is performed on training rows only.

    Sampling uses replacement and retains the original training-set size.
    Loss weights are calculated after resampling.
    """
    if sampling_alpha > 0:
        sampling_weights = get_row_weights(y, sampling_alpha)
        probabilities = sampling_weights / sampling_weights.sum()

        rng = np.random.default_rng(RANDOM_STATE)

        indices = rng.choice(
            np.arange(len(y)),
            size=len(y),
            replace=True,
            p=probabilities,
        )

        X_fit = X.iloc[indices].reset_index(drop=True)
        y_fit = y.iloc[indices].reset_index(drop=True)
    else:
        X_fit = X.reset_index(drop=True)
        y_fit = y.reset_index(drop=True)

    loss_weights = None

    if loss_alpha > 0:
        loss_weights = get_row_weights(y_fit, loss_alpha)

    return X_fit, y_fit, loss_weights


def evaluate(model, X, y, config_name):
    predictions = model.predict(X)

    report = classification_report(
        y,
        predictions,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    severe_precision = np.mean([
        report["60-119"]["precision"],
        report["120+"]["precision"],
    ])

    severe_recall = np.mean([
        report["60-119"]["recall"],
        report["120+"]["recall"],
    ])

    metrics = {
        "config": config_name,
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
        "predicted_severe_share": np.mean(
            np.isin(predictions, [3, 4])
        ),
        "actual_severe_share": np.mean(
            np.isin(y, [3, 4])
        ),
    }

    per_class = []

    for class_name in CLASS_NAMES:
        values = report[class_name]
        per_class.append({
            "config": config_name,
            "class": class_name,
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1-score"],
            "support": values["support"],
        })

    matrix = confusion_matrix(y, predictions, labels=CLASS_IDS)

    confusion = pd.DataFrame(
        matrix,
        index=[f"actual_{name}" for name in CLASS_NAMES],
        columns=[f"predicted_{name}" for name in CLASS_NAMES],
    )

    return metrics, pd.DataFrame(per_class), confusion


def is_pareto_efficient(df):
    """
    Pareto efficiency across:
    macro F1, severe precision and severe recall.

    A configuration is dominated if another configuration is at least
    as good on all three metrics and strictly better on at least one.
    """
    values = df[
        [
            "macro_f1",
            "severe_precision_mean",
            "severe_recall_mean",
        ]
    ].to_numpy()

    efficient = []

    for i, candidate in enumerate(values):
        dominated = False

        for j, other in enumerate(values):
            if i == j:
                continue

            at_least_as_good = np.all(other >= candidate)
            strictly_better = np.any(other > candidate)

            if at_least_as_good and strictly_better:
                dominated = True
                break

        efficient.append(not dominated)

    return efficient


def main():
    print("=" * 90)
    print("AIRRECOVER AI — SAMPLING INTENSITY EXPERIMENT")
    print("=" * 90)

    X_q1, y_q1 = load_dataset("q1")
    X_q2, y_q2 = load_dataset("q2")

    print("\nQ1 training distribution:")
    print(
        y_q1.value_counts(normalize=True)
        .reindex(CLASS_IDS)
        .mul(100)
        .round(2)
        .to_string()
    )

    print("\nQ2 validation distribution:")
    print(
        y_q2.value_counts(normalize=True)
        .reindex(CLASS_IDS)
        .mul(100)
        .round(2)
        .to_string()
    )

    results = []
    all_per_class = []

    total_configs = len(SAMPLING_EXPONENTS) * len(LOSS_EXPONENTS)
    completed = 0

    for sampling_alpha in SAMPLING_EXPONENTS:
        for loss_alpha in LOSS_EXPONENTS:
            completed += 1

            config_name = (
                f"sampling_{sampling_alpha:.2f}"
                f"_loss_{loss_alpha:.2f}"
            )

            print(
                f"\n[{completed}/{total_configs}] "
                f"Training {config_name}"
            )

            X_fit, y_fit, sample_weights = prepare_training_data(
                X_q1,
                y_q1,
                sampling_alpha,
                loss_alpha,
            )

            print(
                "Training distribution after sampling:",
                y_fit.value_counts(normalize=True)
                .reindex(CLASS_IDS)
                .round(3)
                .to_dict(),
            )

            model = build_pipeline()

            start = time.perf_counter()

            fit_kwargs = {}
            if sample_weights is not None:
                fit_kwargs["model__sample_weight"] = sample_weights

            model.fit(X_fit, y_fit, **fit_kwargs)

            training_seconds = time.perf_counter() - start

            metrics, per_class, confusion = evaluate(
                model,
                X_q2,
                y_q2,
                config_name,
            )

            metrics.update({
                "sampling_alpha": sampling_alpha,
                "loss_alpha": loss_alpha,
                "training_seconds": round(training_seconds, 2),
            })

            results.append(metrics)
            all_per_class.append(per_class)

            confusion.to_csv(
                REPORT_DIR / f"{config_name}_q2_confusion.csv"
            )

            print(
                f"Macro F1: {metrics['macro_f1']:.4f} | "
                f"Severe precision: "
                f"{metrics['severe_precision_mean']:.4f} | "
                f"Severe recall: "
                f"{metrics['severe_recall_mean']:.4f} | "
                f"Predicted severe: "
                f"{metrics['predicted_severe_share']:.2%} | "
                f"Time: {training_seconds:.1f}s"
            )

            del model

    results_df = pd.DataFrame(results)

    results_df["pareto_efficient"] = is_pareto_efficient(
        results_df
    )

    results_df = results_df.sort_values(
        ["pareto_efficient", "macro_f1"],
        ascending=[False, False],
    )

    results_df.to_csv(
        REPORT_DIR / "q2_sampling_intensity_comparison.csv",
        index=False,
    )

    per_class_df = pd.concat(all_per_class, ignore_index=True)

    per_class_df.to_csv(
        REPORT_DIR / "q2_all_per_class_metrics.csv",
        index=False,
    )

    pareto_df = results_df[
        results_df["pareto_efficient"]
    ]

    pareto_df.to_csv(
        REPORT_DIR / "q2_pareto_configurations.csv",
        index=False,
    )

    print("\n" + "=" * 90)
    print("Q2 CONFIGURATION RESULTS")
    print("=" * 90)

    print(
        results_df[
            [
                "config",
                "macro_f1",
                "weighted_f1",
                "severe_precision_mean",
                "severe_recall_mean",
                "120_plus_precision",
                "120_plus_recall",
                "predicted_severe_share",
                "pareto_efficient",
            ]
        ].to_string(index=False)
    )

    print("\nPareto-efficient configurations:")
    print(
        pareto_df[
            [
                "config",
                "macro_f1",
                "severe_precision_mean",
                "severe_recall_mean",
                "120_plus_precision",
                "120_plus_recall",
            ]
        ].to_string(index=False)
    )

    summary = {
        "experiment": "delay_severity_sampling_intensity",
        "training_split": "Q1 2025",
        "validation_split": "Q2 2025",
        "sampling_exponents": SAMPLING_EXPONENTS,
        "loss_exponents": LOSS_EXPONENTS,
        "number_of_configurations": total_configs,
        "selection_note": (
            "No model was automatically selected or saved. "
            "Review the Q2 trade-offs before choosing configurations "
            "for retrospective Q3 evaluation."
        ),
    }

    with open(REPORT_DIR / "experiment_metadata.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\nExperiment completed.")
    print("Reports saved to:", REPORT_DIR)
    print("No model artifacts were overwritten.")


if __name__ == "__main__":
    main()
