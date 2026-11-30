"""
tune_lightgbm.py — AirRecover AI: LightGBM Round 2 Hyperparameter Search

Trains on Q1, evaluates on Q2. Q3 is never touched.

Key fixes over Round 1:
  - subsample_freq=1 to actually activate row subsampling.
  - Custom PR-AUC early stopping metric (not ROC-AUC proxy).
  - Correct scale_pos_weight computed from Q1 class distribution.
  - min_child_samples explored alongside num_leaves.
  - scale_pos_weight values tested including the true class ratio.

Each experiment is an isolated override over a fixed baseline.
Results are ranked by Q2 PR-AUC and saved to reports/.
"""

from pathlib import Path
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/lightgbm_tuning"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FEATURES
# ============================================================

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

CATEGORICAL_FEATURES = ["Origin", "Dest"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(quarter):
    path = DATA_DIR / f"delay_classification_{quarter}_2025.csv"

    df = pd.read_csv(path)

    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    # FlightDate is retained for chronological splitting but is never
    # passed to the model — it is excluded from FEATURES.
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()
    dates = pd.to_datetime(df["FlightDate"], errors="coerce")

    return X, y, dates


# ============================================================
# PREPROCESSING
#
# No StandardScaler: LightGBM is a tree model and does not
# require feature scaling. Numeric imputation uses median to
# handle missing historical statistics for first-day flights.
# OHE sparse_output=False required by LightGBM via sklearn
# Pipeline (LightGBM cannot consume scipy sparse matrices
# when wrapped in a Pipeline this way).
# ============================================================

def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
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
# CUSTOM PR-AUC EARLY STOPPING METRIC
#
# LightGBM's native "average_precision" does not exist.
# We define a custom eval function so early stopping directly
# optimises the same metric we use to rank experiments.
#
# This function is passed to model.fit() via eval_metric.
# ============================================================

def pr_auc_eval(y_true, y_pred):
    score = average_precision_score(y_true, y_pred)
    return "pr_auc", score, True

# ============================================================
# EXPERIMENT DEFINITIONS
#
# All experiments share a fixed baseline dict.
# Each entry is (name, overrides) — overrides are merged onto
# the baseline so each experiment changes exactly one concern.
#
# IMPORTANT: subsample only activates when subsample_freq > 0.
# Round 1 "row_subsampling" experiment had subsample_freq=0
# (the default), so row subsampling was silently disabled.
# All subsampling experiments here use subsample_freq=1.
# ============================================================

def build_experiments(scale_pos_weight_true):
    """
    Returns a list of dicts with keys: name, params, use_early_stopping.

    scale_pos_weight_true: computed from Q1 as negatives/positives.
    """

    # -----------------------------------------------------------
    # Fixed baseline — matches Round 1 original configuration.
    # subsample_freq=0 intentionally preserved for the two
    # anchor experiments so Round 1 results are reproducible.
    # -----------------------------------------------------------
    baseline = dict(
        n_estimators=500,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        learning_rate=0.05,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=2.0,
        scale_pos_weight=4.02,
    )

    raw_experiments = [
        # ----------------------------------------------------------
        # Sanity anchors: reproduce Round 1 baseline and best result.
        # These confirm reproducibility before changing anything.
        # ----------------------------------------------------------
        (
            "00_baseline_corrected",
            {},
            False,
        ),
        (
            "01_leaves15_anchor",
            {"num_leaves": 15},
            False,
        ),

        # ----------------------------------------------------------
        # Group A: num_leaves × min_child_samples
        # Hypothesis: num_leaves=15 wins because it reduces variance.
        # Raising min_child_samples adds further leaf regularisation.
        # We test whether the two levers compound or conflict.
        # ----------------------------------------------------------
        (
            "02_leaves15_minsamp100",
            {"num_leaves": 15, "min_child_samples": 100},
            False,
        ),
        (
            "03_leaves15_minsamp200",
            {"num_leaves": 15, "min_child_samples": 200},
            False,
        ),
        (
            "04_leaves20_minsamp100",
            {"num_leaves": 20, "min_child_samples": 100},
            False,
        ),

        # ----------------------------------------------------------
        # Group B: learning_rate × n_estimators
        # Lower lr requires more trees to converge but generalises
        # better. Early stopping is used so n_estimators is an
        # upper bound, not a fixed budget.
        # ----------------------------------------------------------
        (
            "05_leaves15_lr02_1000est",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "learning_rate": 0.02,
                "n_estimators": 1000,
            },
            True,
        ),
        (
            "06_leaves15_lr02_2000est",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "learning_rate": 0.02,
                "n_estimators": 2000,
            },
            True,
        ),

        # ----------------------------------------------------------
        # Group C: Fix the Round 1 subsampling bug.
        # subsample_freq=1 activates Bagging-style row sampling each
        # boosting round. Round 1 "row_subsampling" had freq=0 and
        # therefore no actual row subsampling occurred.
        # ----------------------------------------------------------
        (
            "07_fix_subsampling",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "subsample": 0.8,
                "subsample_freq": 1,
            },
            False,
        ),
        (
            "08_subsampling_lr02",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "learning_rate": 0.02,
                "n_estimators": 1000,
                "subsample": 0.8,
                "subsample_freq": 1,
            },
            True,
        ),

        # ----------------------------------------------------------
        # Group D: Regularisation
        # reg_alpha (L1) is untested in Round 1. With correlated
        # feature pairs (7d/28d origin and route stats), L1 may
        # zero out the weaker of two correlated features.
        # reg_lambda=5.0 tests stronger L2 beyond Round 1.
        # ----------------------------------------------------------
        (
            "09_stronger_lambda",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "reg_lambda": 5.0,
            },
            False,
        ),
        (
            "10_add_alpha",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "reg_alpha": 0.5,
            },
            False,
        ),
        (
            "11_alpha_and_lambda",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "reg_alpha": 0.5,
                "reg_lambda": 5.0,
            },
            False,
        ),

        # ----------------------------------------------------------
        # Group E: scale_pos_weight
        # The baseline uses 4.02, which equals the actual Q1 class
        # imbalance ratio (negatives / positives). This is a valid
        # starting point. However, the optimal weight for PR-AUC
        # need not equal the raw class ratio: lower weights can
        # improve score separation and lift the precision-recall curve
        # even when recall falls. We test three values below 4.02
        # to find the best threshold-agnostic operating point.
        # ----------------------------------------------------------
        (
            "12_weight_3",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "scale_pos_weight": 3.0,
            },
            False,
        ),
        (
            "13_lower_class_weight",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "scale_pos_weight": 2.0,
            },
            False,
        ),
        (
            "14_neutral_class_weight",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "scale_pos_weight": 1.0,
            },
            False,
        ),

        # ----------------------------------------------------------
        # Group F: Combined best-guess configuration.
        # Assembles the most promising settings from groups A–E.
        # Evaluated last so earlier anchors are not contaminated.
        # Uses early stopping to find optimal n_estimators.
        # ----------------------------------------------------------
        (
            "15_combined_best",
            {
                "num_leaves": 15,
                "min_child_samples": 100,
                "learning_rate": 0.02,
                "n_estimators": 2000,
                "subsample": 0.8,
                "subsample_freq": 1,
                "reg_alpha": 0.5,
                "reg_lambda": 5.0,
                "scale_pos_weight": scale_pos_weight_true,
            },
            True,
        ),
    ]

    return [
        {
            "name": name,
            "params": {**baseline, **overrides},
            "use_early_stopping": use_es,
        }
        for name, overrides, use_es in raw_experiments
    ]


# ============================================================
# TRAINING AND EVALUATION
# ============================================================

def train_and_evaluate(
    experiment,
    X_train, y_train,          # full Q1 — used by fixed-budget experiments
    X_es_train, y_es_train,    # Q1 fit portion — used by early-stopping experiments
    X_es_hold, y_es_hold,      # Q1 holdout portion — ES monitor (never touches Q2)
    X_valid, y_valid,          # Q2 — final ranking only, never seen during ES
):
    """
    Fits a LightGBM pipeline and returns a result dict.

    Fixed-budget experiments (use_early_stopping=False):
      Fit on full Q1. n_estimators is a hard budget.

    Early-stopping experiments (use_early_stopping=True):
      Fit on Q1 fit portion, monitor PR-AUC on Q1 ES holdout to find
      the optimal iteration count. The final Q2 PR-AUC is then computed
      without Q2 ever influencing n_estimators. This avoids using Q2
      twice (once for stopping, once for ranking).

    The preprocessor is always fit on the training portion only.
    Q2 is always transformed with the Q1-fitted preprocessor.
    """

    name = experiment["name"]
    params = experiment["params"]
    use_early_stopping = experiment["use_early_stopping"]

    preprocessor = build_preprocessor()

    start = time.perf_counter()

    if use_early_stopping:
        # Fit preprocessor on the Q1 fit portion only.
        X_fit_t  = preprocessor.fit_transform(X_es_train, y_es_train)
        # Transform the Q1 holdout with the fitted Q1 preprocessor.
        X_hold_t = preprocessor.transform(X_es_hold)

        # Step 3: Fit the LGBMClassifier directly with early stopping.
        # metric="None" suppresses LightGBM's default binary log-loss so
        # only the custom pr_auc_eval metric is monitored. Without this,
        # LightGBM registers both metrics and early_stopping may monitor
        # the wrong one (the first metric seen, which is log-loss).
        # first_metric_only=True makes the stopping objective explicit.
        classifier = LGBMClassifier(
            **{k: v for k, v in params.items()},
            verbosity=-1,
            n_jobs=-1,
            random_state=42,
            metric="None",
        )

        classifier.fit(
            X_fit_t,
            y_es_train,
            eval_X=X_hold_t,
            eval_y=y_es_hold,
            eval_metric=pr_auc_eval,
            callbacks=[
                early_stopping(
                    stopping_rounds=50,
                    first_metric_only=True,
                    verbose=False,
                ),
            ],
        )

        best_iteration = classifier.best_iteration_

        # Reconstruct the pipeline so predict_proba works uniformly.
        # Note: preprocessor was fit on Q1 fit portion — Q2 is
        # transformed with the same fitted preprocessor below.
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ])

    else:
        # Fixed-budget: fit on full Q1, no early stopping.
        best_iteration = params["n_estimators"]

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LGBMClassifier(
                **params,
                verbosity=-1,
                n_jobs=-1,
                random_state=42,
            )),
        ])

        pipeline.fit(X_train, y_train)

    training_seconds = time.perf_counter() - start

    probabilities = pipeline.predict_proba(X_valid)[:, 1]

    pr_auc = average_precision_score(y_valid, probabilities)
    roc_auc = roc_auc_score(y_valid, probabilities)

    # F1 at default 0.5 threshold — informational only.
    predictions = (probabilities >= 0.5).astype(int)
    f1 = f1_score(y_valid, predictions, zero_division=0)

    return {
        "experiment": name,
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "f1": round(f1, 6),
        "best_iteration": best_iteration,
        "training_seconds": round(training_seconds, 2),
        "early_stopping": use_early_stopping,
        "parameters": json.dumps(params),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("AIRRECOVER AI — LIGHTGBM ROUND 2 HYPERPARAMETER SEARCH")
    print("=" * 70)

    # Q3 is never loaded during tuning.
    X_train_full, y_train_full, dates_q1 = load_dataset("q1")
    X_valid, y_valid, _ = load_dataset("q2")

    positive = int((y_train_full == 1).sum())
    negative = int((y_train_full == 0).sum())
    scale_pos_weight_true = negative / positive

    # ------------------------------------------------------------------
    # Chronological Q1 split for early stopping.
    #
    # Q2 is used only for final ranking across experiments — it must not
    # also determine the number of boosting rounds, as that would use Q2
    # twice and inflate the best-observed PR-AUC optimistically.
    #
    # Instead, we split Q1 at its chronological midpoint: the final month
    # (March) becomes an inner early-stopping holdout. This holdout is
    # strictly after the training portion and introduces no temporal leakage.
    # Q2 (Apr–Jun) sees neither the training data nor the ES holdout.
    # ------------------------------------------------------------------
    es_cutoff = dates_q1.quantile(0.75)  # ~last quarter of Q1
    es_mask = dates_q1 >= es_cutoff

    X_es_train = X_train_full[~es_mask].reset_index(drop=True)
    y_es_train = y_train_full[~es_mask].reset_index(drop=True)
    X_es_hold  = X_train_full[es_mask].reset_index(drop=True)
    y_es_hold  = y_train_full[es_mask].reset_index(drop=True)

    print(f"\nQ1 training records:   {len(X_train_full):,}")
    print(f"  ES fit portion:      {len(X_es_train):,}  (before {es_cutoff.date()})")
    print(f"  ES holdout portion:  {len(X_es_hold):,}   (from  {es_cutoff.date()})")
    print(f"Q2 validation records: {len(X_valid):,}")
    print(f"Positive (Q1 full):    {positive:,}")
    print(f"Negative (Q1 full):    {negative:,}")
    print(f"True imbalance ratio:  {scale_pos_weight_true:.4f}")
    print()
    print("Metric: Q2 PR-AUC (primary) | ROC-AUC (secondary)")
    print("Random Forest Q2 baseline:  PR-AUC=0.4119")
    print()

    experiments = build_experiments(scale_pos_weight_true)

    results = []

    print("=" * 70)
    print("EXPERIMENTS")
    print("=" * 70)

    for experiment in experiments:
        name = experiment["name"]
        es_flag = "[ES]" if experiment["use_early_stopping"] else "    "
        print(f"\n{es_flag} Training: {name}")

        try:
            result = train_and_evaluate(
                experiment,
                X_train_full, y_train_full,
                X_es_train, y_es_train,
                X_es_hold,  y_es_hold,
                X_valid, y_valid,
            )
            results.append(result)

            print(
                f"     PR-AUC={result['pr_auc']:.6f} | "
                f"ROC-AUC={result['roc_auc']:.6f} | "
                f"F1={result['f1']:.4f} | "
                f"Iter={result['best_iteration']} | "
                f"Time={result['training_seconds']:.1f}s"
            )

        except Exception as exc:
            print(f"     FAILED: {exc}")
            results.append({
                "experiment": name,
                "pr_auc": float("nan"),
                "roc_auc": float("nan"),
                "f1": float("nan"),
                "best_iteration": -1,
                "training_seconds": -1,
                "early_stopping": experiment["use_early_stopping"],
                "parameters": json.dumps(experiment["params"]),
            })

    # ============================================================
    # RANKING AND OUTPUT
    # ============================================================

    results_df = (
        pd.DataFrame(results)
        .sort_values("pr_auc", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 70)
    print("VALIDATION RANKING (Q2 PR-AUC)")
    print("=" * 70)

    display_cols = [
        "experiment", "pr_auc", "roc_auc", "f1",
        "best_iteration", "training_seconds",
    ]
    print(results_df[display_cols].to_string(index=False))

    best = results_df.iloc[0]

    print("\n" + "=" * 70)
    print("BEST CONFIGURATION")
    print("=" * 70)
    print(f"Experiment:    {best['experiment']}")
    print(f"Q2 PR-AUC:     {best['pr_auc']:.6f}")
    print(f"Q2 ROC-AUC:    {best['roc_auc']:.6f}")
    print(f"Best iter:     {best['best_iteration']}")
    print(f"Early stop:    {best['early_stopping']}")
    print(f"vs RF baseline: {best['pr_auc'] - 0.4119:+.6f}")
    print()

    best_params = json.loads(best["parameters"])
    print("Parameters:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    # ============================================================
    # SAVE
    # ============================================================

    csv_path = REPORT_DIR / "lightgbm_round2_q2.csv"
    results_df.to_csv(csv_path, index=False)

    summary = {
        "round": 2,
        "train_quarter": "Q1",
        "validation_quarter": "Q2",
        "selection_metric": "pr_auc",
        "rf_baseline_pr_auc": 0.4119,
        "best_experiment": best["experiment"],
        "best_pr_auc": float(best["pr_auc"]),
        "best_roc_auc": float(best["roc_auc"]),
        "best_iteration": int(best["best_iteration"]),
        "best_parameters": best_params,
        "gap_vs_rf": round(float(best["pr_auc"]) - 0.4119, 6),
        "all_results": [
            {
                k: (v if not isinstance(v, float) or not np.isnan(v) else None)
                for k, v in r.items()
            }
            for r in results
        ],
    }

    json_path = REPORT_DIR / "lightgbm_round2_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)

    print(f"Results saved to: {csv_path}")
    print(f"Summary saved to: {json_path}")
    print("\nLightGBM Round 2 search completed.")


if __name__ == "__main__":
    main()
