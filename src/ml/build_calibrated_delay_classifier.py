"""Build a deployable, calibrated binary delay classifier.

This replaces the disconnect in the original calibration experiment
(`calibrate_delay_classifier.py`):

  * That script trained its own Random Forest on only the first 80% of
    Q1 and calibrated it on the remaining 20% of Q1. It never saved a
    calibrated artifact to disk, and the model it calibrated was NOT
    the model that `train_delay_classifier.py` saves to
    `models/delay_classification/best_delay_classifier.joblib` (which
    is trained on Q1+Q2 combined and selected by Q2 PR-AUC).
  * `analyze_calibrated_thresholds.py` then picked an F1-optimal
    threshold from that disconnected experiment's Q2 predictions --
    a threshold that was never attached to the deployed model or used
    by `inference.py`, which instead hardcodes a 0.35/0.60 probability
    split directly inside its risk-level rule.

This script produces one artifact that is actually consistent end to
end:
  1. The same classifier family/hyperparameters as the deployed model
     (Random Forest, matching `train_delay_classifier.py`).
  2. Fit on a chronological majority of Q1+Q2 (the same data the
     deployed model is trained on), with a held-out *tail* of
     Q1+Q2 reserved only for calibration and threshold selection --
     never used for fitting, so there is no leakage.
  3. Calibration method (sigmoid vs isotonic vs raw) chosen on that
     held-out slice using Brier score, log loss, PR-AUC and ROC-AUC
     together, not Q3.
  4. An operating threshold chosen on that same held-out slice, with
     the selection rule explicit and reproducible -- not a value
     copied in from an unrelated experiment.
  5. Q3 used only for a single retrospective report, with its
     "already touched" caveat recorded in the saved metadata.

Run with: python -m src.ml.build_calibrated_delay_classifier
"""
from pathlib import Path
import json
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifact_metadata import build_metadata  # noqa: E402

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_classification"
REPORT_DIR = ROOT / "reports/level_3/calibration"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDel15"
RANDOM_SEED = 42
# Fraction of chronologically-ordered Q1+Q2 dates reserved for
# calibration + threshold selection. Never used for fitting.
HOLDOUT_FRACTION = 0.15
THRESHOLD_GRID = np.round(np.arange(0.10, 0.76, 0.01), 4)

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


def load_quarter(quarter: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"delay_classification_{quarter}_2025.csv")


def build_pipeline() -> Pipeline:
    """Same preprocessing + model family/hyperparameters as the deployed
    classifier in train_delay_classifier.py's `random_forest` entry, so
    the calibrated artifact is a calibrated version of the SAME model
    that would otherwise be deployed uncalibrated."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=50,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", classifier)])


def score(y_true, probabilities) -> dict:
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities)),
        "mean_probability": float(np.mean(probabilities)),
    }


def reliability_bins(y_true, probabilities, n_bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(probabilities, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_low": edges[b],
            "bin_high": edges[b + 1],
            "n": int(mask.sum()),
            "mean_predicted": float(np.mean(probabilities[mask])),
            "observed_rate": float(np.mean(np.asarray(y_true)[mask])),
        })
    return pd.DataFrame(rows)


def select_threshold(y_true, probabilities) -> tuple[float, dict]:
    """Pick the threshold maximizing F1 on the supplied (Q2-only) data.
    Returns the threshold and the metrics at that threshold."""
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}
    for t in THRESHOLD_GRID:
        preds = (probabilities >= t).astype(int)
        f1 = f1_score(y_true, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(t)
            best_metrics = {
                "f1": float(f1),
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
            }
    return best_threshold, best_metrics


def main():
    print("=" * 70)
    print("AIRRECOVER AI — DEPLOYABLE CALIBRATED DELAY CLASSIFIER")
    print("=" * 70)

    q1 = load_quarter("q1")
    q2 = load_quarter("q2")
    q3 = load_quarter("q3")

    q12 = pd.concat([q1, q2], ignore_index=True)
    q12["FlightDate"] = pd.to_datetime(q12["FlightDate"])
    q12 = q12.sort_values("FlightDate").reset_index(drop=True)

    unique_dates = np.sort(q12["FlightDate"].unique())
    split_index = int(len(unique_dates) * (1 - HOLDOUT_FRACTION))
    holdout_start = unique_dates[split_index]

    fit_mask = q12["FlightDate"] < holdout_start
    holdout_mask = ~fit_mask

    X_fit, y_fit = q12.loc[fit_mask, FEATURES], q12.loc[fit_mask, TARGET].astype(int)
    X_hold, y_hold = q12.loc[holdout_mask, FEATURES], q12.loc[holdout_mask, TARGET].astype(int)
    X_q3, y_q3 = q3[FEATURES], q3[TARGET].astype(int)

    print(f"Fit records (Q1+Q2, earliest {1 - HOLDOUT_FRACTION:.0%}): {len(X_fit):,}")
    print(f"Calibration/threshold holdout (Q1+Q2 tail): {len(X_hold):,}")
    print(f"Holdout begins: {pd.Timestamp(holdout_start).date()}")
    print(f"Q3 retrospective records: {len(X_q3):,} (already used in earlier model comparisons -- not a pristine holdout)")

    print("\nFitting base Random Forest on fit split...")
    base_model = build_pipeline()
    base_model.fit(X_fit, y_fit)

    raw_hold_probs = base_model.predict_proba(X_hold)[:, 1]

    print("Fitting sigmoid calibration on holdout split...")
    frozen = FrozenEstimator(base_model)
    sigmoid_model = CalibratedClassifierCV(estimator=frozen, method="sigmoid")
    sigmoid_model.fit(X_hold, y_hold)

    print("Fitting isotonic calibration on holdout split...")
    isotonic_model = CalibratedClassifierCV(estimator=frozen, method="isotonic")
    isotonic_model.fit(X_hold, y_hold)

    sigmoid_hold_probs = sigmoid_model.predict_proba(X_hold)[:, 1]
    isotonic_hold_probs = isotonic_model.predict_proba(X_hold)[:, 1]

    comparison = pd.DataFrame([
        {"method": "raw", **score(y_hold, raw_hold_probs)},
        {"method": "sigmoid", **score(y_hold, sigmoid_hold_probs)},
        {"method": "isotonic", **score(y_hold, isotonic_hold_probs)},
    ])
    comparison.to_csv(REPORT_DIR / "deployed_calibration_comparison_q1q2_holdout.csv", index=False)
    print("\nCalibration comparison (Q1+Q2 holdout, NOT Q3):")
    print(comparison.round(5).to_string(index=False))

    # Selection rule: lowest Brier score on the holdout, i.e. the
    # calibration method (including "raw") with the best probability
    # quality, not merely the best discrimination (PR-AUC/ROC-AUC do
    # not change under monotonic calibration transforms in a way that
    # would justify choosing on them here).
    best_row = comparison.loc[comparison["brier_score"].idxmin()]
    best_method = best_row["method"]
    print(f"\nSelected calibration method (lowest holdout Brier score): {best_method}")

    method_probs = {"raw": raw_hold_probs, "sigmoid": sigmoid_hold_probs, "isotonic": isotonic_hold_probs}
    method_models = {"raw": base_model, "sigmoid": sigmoid_model, "isotonic": isotonic_model}

    deployable_model = method_models[best_method]
    threshold, threshold_metrics = select_threshold(y_hold, method_probs[best_method])
    print(f"Selected threshold (max F1 on Q1+Q2 holdout): {threshold:.3f}")
    print(f"  precision={threshold_metrics['precision']:.4f} recall={threshold_metrics['recall']:.4f} f1={threshold_metrics['f1']:.4f}")

    bins_df = reliability_bins(y_hold, method_probs[best_method])
    bins_df.to_csv(REPORT_DIR / "deployed_calibration_reliability_q1q2_holdout.csv", index=False)

    # Retrospective Q3 report only -- NOT used to pick method or threshold.
    q3_probs = deployable_model.predict_proba(X_q3)[:, 1]
    q3_metrics = score(y_q3, q3_probs)
    q3_preds = (q3_probs >= threshold).astype(int)
    q3_metrics.update({
        "precision_at_selected_threshold": float(precision_score(y_q3, q3_preds, zero_division=0)),
        "recall_at_selected_threshold": float(recall_score(y_q3, q3_preds, zero_division=0)),
        "f1_at_selected_threshold": float(f1_score(y_q3, q3_preds, zero_division=0)),
    })
    pd.DataFrame([q3_metrics]).to_csv(REPORT_DIR / "deployed_calibration_q3_retrospective.csv", index=False)
    print("\nQ3 retrospective (reporting only):")
    print(pd.DataFrame([q3_metrics]).round(5).to_string(index=False))

    model_path = MODEL_DIR / "calibrated_delay_classifier.joblib"
    joblib.dump(deployable_model, model_path)

    metadata = build_metadata(
        root=ROOT,
        model_name="random_forest" if best_method == "raw" else f"random_forest+{best_method}_calibration",
        target=TARGET,
        training_script="src/ml/build_calibrated_delay_classifier.py",
        training_period=f"Q1+Q2 2025, earliest {1 - HOLDOUT_FRACTION:.0%} of dates ({len(X_fit):,} records)",
        validation_period=f"Q1+Q2 2025 holdout tail from {pd.Timestamp(holdout_start).date()} ({len(X_hold):,} records)",
        evaluation_period=f"Q3 2025 ({len(X_q3):,} records, retrospective only)",
        selected_configuration={
            "classifier": "RandomForestClassifier",
            "n_estimators": 200, "max_depth": 20, "min_samples_leaf": 50,
            "class_weight": "balanced_subsample",
            "calibration_method": best_method,
        },
        validation_metrics={
            "holdout": dict(best_row.drop(labels=["method"])),
            "holdout_at_threshold": threshold_metrics,
            "q3_retrospective": q3_metrics,
        },
        random_seed=RANDOM_SEED,
        calibration_method=best_method,
        selected_threshold=threshold,
        threshold_selection_basis=(
            "Max F1 over a 0.10-0.75 grid, evaluated on the Q1+Q2 chronological "
            "holdout tail only (never Q3)."
        ),
        extra_notes=(
            "This is the calibrated, deployable counterpart to "
            "models/delay_classification/best_delay_classifier.joblib. "
            "inference.py should prefer this artifact and its threshold "
            "when present; the uncalibrated artifact remains available as "
            "a labeled raw-probability fallback."
        ),
    )
    with open(MODEL_DIR / "calibrated_feature_schema.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\nSaved calibrated artifact: {model_path.relative_to(ROOT)}")
    print(f"Saved metadata: {(MODEL_DIR / 'calibrated_feature_schema.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
