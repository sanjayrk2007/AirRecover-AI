from pathlib import Path
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_classification/advanced"
REPORT_DIR = ROOT / "reports/level_3/model_comparison"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDel15"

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


# ============================================================
# DATA
# ============================================================

def load_dataset(quarter):
    path = DATA_DIR / f"delay_classification_{quarter}_2025.csv"
    df = pd.read_csv(path)

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    return X, y


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor(scale_numeric=True):
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


# ============================================================
# MODEL FACTORY
# ============================================================

def build_models(y_train):
    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())
    scale_pos_weight = negative / positive

    return {
        "dummy": (
            DummyClassifier(strategy="prior"),
            True,
        ),

        "logistic_regression": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
            True,
        ),

        "decision_tree": (
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_leaf=100,
                class_weight="balanced",
                random_state=42,
            ),
            True,
        ),

        "random_forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_leaf=50,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
            True,
        ),

        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=42,
            ),
            True,
        ),

        "xgboost": (
            XGBClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=42,
            ),
            False,
        ),

        "lightgbm": (
            LGBMClassifier(
                n_estimators=500,
                max_depth=-1,
                num_leaves=31,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                scale_pos_weight=scale_pos_weight,
                verbosity=-1,
                n_jobs=-1,
                random_state=42,
            ),
            False,
        ),

        "mlp": (
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=0.001,
                batch_size=2048,
                learning_rate_init=0.001,
                max_iter=40,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                random_state=42,
            ),
            True,
        ),
    }


# ============================================================
# PIPELINE
# ============================================================

def build_pipeline(estimator, scale_numeric):
    return Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric)),
        ("model", estimator),
    ])


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, X, y):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "pr_auc": average_precision_score(y, probabilities),
        "roc_auc": roc_auc_score(y, probabilities),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("AIRRECOVER AI — ADVANCED DELAY CLASSIFICATION")
    print("=" * 70)

    X_q1, y_q1 = load_dataset("q1")
    X_q2, y_q2 = load_dataset("q2")
    X_q3, y_q3 = load_dataset("q3")

    print(f"Q1 training:   {len(X_q1):,}")
    print(f"Q2 validation: {len(X_q2):,}")
    print(f"Q3 test:       {len(X_q3):,}")

    validation_results = []

    # --------------------------------------------------------
    # Q1 TRAINING / Q2 VALIDATION
    # --------------------------------------------------------

    print("\n========== VALIDATION EXPERIMENTS ==========")

    for name, (estimator, scale_numeric) in build_models(y_q1).items():
        print(f"\nTraining {name}...")

        pipeline = build_pipeline(estimator, scale_numeric)

        start = time.perf_counter()
        pipeline.fit(X_q1, y_q1)
        training_time = time.perf_counter() - start

        metrics = evaluate_model(pipeline, X_q2, y_q2)

        validation_results.append({
            "model": name,
            "training_seconds": round(training_time, 2),
            **metrics,
        })

        print(
            f"PR-AUC={metrics['pr_auc']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"F1={metrics['f1']:.4f}"
        )

        del pipeline

    validation_df = pd.DataFrame(validation_results)
    validation_df = validation_df.sort_values(
        "pr_auc", ascending=False
    )

    validation_path = REPORT_DIR / "delay_classification_advanced_validation.csv"
    validation_df.to_csv(validation_path, index=False)

    print("\n========== VALIDATION RANKING ==========")
    print(validation_df.to_string(index=False))

    # --------------------------------------------------------
    # SELECT TOP 3
    # --------------------------------------------------------

    candidates = validation_df[
        validation_df["model"] != "dummy"
    ].head(3)["model"].tolist()

    print("\nSelected candidates for Q3 testing:")
    print(candidates)

    # --------------------------------------------------------
    # FINAL TRAINING ON Q1 + Q2
    # --------------------------------------------------------

    X_train = pd.concat([X_q1, X_q2], ignore_index=True)
    y_train = pd.concat([y_q1, y_q2], ignore_index=True)

    final_results = []

    print("\n========== FINAL Q3 EVALUATION ==========")

    for name in candidates:
        estimator, scale_numeric = build_models(y_train)[name]
        pipeline = build_pipeline(estimator, scale_numeric)

        print(f"\nRetraining {name} on Q1 + Q2...")

        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_time = time.perf_counter() - start

        metrics = evaluate_model(pipeline, X_q3, y_q3)

        final_results.append({
            "model": name,
            "training_seconds": round(training_time, 2),
            **metrics,
        })

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)

        print(
            f"Q3 PR-AUC={metrics['pr_auc']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"F1={metrics['f1']:.4f}"
        )

        del pipeline

    final_df = pd.DataFrame(final_results).sort_values(
        "pr_auc", ascending=False
    )

    final_path = REPORT_DIR / "delay_classification_advanced_q3.csv"
    final_df.to_csv(final_path, index=False)

    print("\n========== FINAL Q3 RANKING ==========")
    print(final_df.to_string(index=False))

    best_model = final_df.iloc[0]["model"]

    with open(REPORT_DIR / "delay_classification_advanced_summary.json", "w") as f:
        json.dump({
            "selection_metric": "validation PR-AUC",
            "selected_candidates": candidates,
            "best_q3_model": best_model,
            "validation_results": validation_results,
            "q3_results": final_results,
        }, f, indent=4)

    print(f"\nBest Q3 candidate: {best_model}")
    print("Advanced classification experiment completed.")


if __name__ == "__main__":
    main()
