# NOTE (ML completion patch): this script is a diagnostic experiment
# only. It trains its own Random Forest on the first 80% of Q1 and
# calibrates it on the remaining 20% of Q1 -- it is NOT the model
# deployed by train_delay_classifier.py (which trains on Q1+Q2 and is
# selected by Q2 PR-AUC), and it never saves a calibrated artifact to
# disk. Its output (reports/level_3/calibration/calibrated_q2_predictions.csv)
# was previously used by analyze_calibrated_thresholds.py to pick a
# threshold that was then never actually wired into any deployed
# model. Kept for historical comparison; for the real, deployable,
# consistently-trained calibrated classifier and its validated
# threshold, see build_calibrated_delay_classifier.py instead.
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/calibration"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDel15"
THRESHOLD = 0.50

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


def load_quarter(quarter):
    df = pd.read_csv(
        DATA_DIR / f"delay_classification_{quarter}_2025.csv"
    )

    return df, df[FEATURES].copy(), df[TARGET].astype(int).copy()


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=50,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def evaluate(name, y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "model": name,
        "pr_auc": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
        "log_loss": log_loss(y_true, probabilities),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "mean_probability": probabilities.mean(),
    }


def main():
    print("Loading Q1 and Q2...")
    q1_df, X_q1, y_q1 = load_quarter("q1")
    q2_df, X_q2, y_q2 = load_quarter("q2")

    # Chronological split inside Q1:
    # First 80% for fitting RF, last 20% for calibration.
    dates = pd.to_datetime(q1_df["FlightDate"])
    unique_dates = np.sort(dates.unique())
    split_index = int(len(unique_dates) * 0.80)
    calibration_start = unique_dates[split_index]

    fit_mask = dates < calibration_start
    calibration_mask = ~fit_mask

    X_fit = X_q1.loc[fit_mask]
    y_fit = y_q1.loc[fit_mask]

    X_cal = X_q1.loc[calibration_mask]
    y_cal = y_q1.loc[calibration_mask]

    print(f"RF training records: {len(X_fit):,}")
    print(f"Calibration records: {len(X_cal):,}")
    print(f"Q2 evaluation records: {len(X_q2):,}")
    print(f"Calibration begins: {pd.Timestamp(calibration_start).date()}")

    print("\nTraining base Random Forest...")
    base_model = build_pipeline()
    base_model.fit(X_fit, y_fit)

    print("Fitting sigmoid calibration...")
    frozen_model = FrozenEstimator(base_model)
    sigmoid_model = CalibratedClassifierCV(
        estimator=frozen_model,
        method="sigmoid",
    )
    sigmoid_model.fit(X_cal, y_cal)
    print("Fitting isotonic calibration...")
    isotonic_model = CalibratedClassifierCV(
        estimator=frozen_model,
        method="isotonic",
    )
    isotonic_model.fit(X_cal, y_cal)

    print("\nGenerating Q2 predictions...")
    raw_probabilities = base_model.predict_proba(X_q2)[:, 1]
    sigmoid_probabilities = sigmoid_model.predict_proba(X_q2)[:, 1]
    isotonic_probabilities = isotonic_model.predict_proba(X_q2)[:, 1]

    results = pd.DataFrame([
        evaluate("Raw Random Forest", y_q2, raw_probabilities),
        evaluate("Sigmoid Calibration", y_q2, sigmoid_probabilities),
        evaluate("Isotonic Calibration", y_q2, isotonic_probabilities),
    ])

    results.to_csv(
        REPORT_DIR / "calibration_comparison.csv",
        index=False,
    )

    predictions = q2_df[
        ["FlightDate", "Origin", "Dest", "CRSDepTime", TARGET]
    ].copy()

    predictions["raw_probability"] = raw_probabilities
    predictions["sigmoid_probability"] = sigmoid_probabilities
    predictions["isotonic_probability"] = isotonic_probabilities

    predictions.to_csv(
        REPORT_DIR / "calibrated_q2_predictions.csv",
        index=False,
    )

    print("\nCALIBRATION COMPARISON")
    print(results.round(4).to_string(index=False))

    print("\nSaved reports to:", REPORT_DIR)


if __name__ == "__main__":
    main()
