from pathlib import Path
import json
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifact_metadata import build_metadata  # noqa: E402

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_regression"
REPORT_DIR = ROOT / "reports/level_3/delay_regression"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "DepDelayMinutes"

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
    df = pd.read_csv(DATA_DIR / f"delay_regression_{quarter}_2025.csv")
    return df[FEATURES].copy(), df[TARGET].astype(float).copy()


def build_preprocessor(dense=False):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=dense)),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
    ])
    return ColumnTransformer(
        [("numeric", num_pipe, NUMERIC_FEATURES), ("categorical", cat_pipe, CATEGORICAL_FEATURES)],
        sparse_threshold=0.0 if dense else 1.0,
    )


def build_models():
    return {
        "dummy_mean": (DummyRegressor(strategy="mean"), False),
        "linear_regression": (LinearRegression(), False),
        "random_forest": (
            RandomForestRegressor(
                n_estimators=50, max_depth=14, min_samples_leaf=50, max_samples=0.5, random_state=42, n_jobs=-1
            ),
            False,
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=42
            ),
            True,
        ),
        "lightgbm": (
            LGBMRegressor(
                objective="regression",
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
            ),
            False,
        ),
    }


def evaluate_predictions(y_true, y_pred):
    y_pred_clipped = np.maximum(0.0, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred_clipped)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred_clipped))),
        "r2": float(r2_score(y_true, y_pred_clipped)),
        "median_ae": float(median_absolute_error(y_true, y_pred_clipped)),
        "mean_bias": float(np.mean(y_pred_clipped - y_true)),
        "mean_actual": float(np.mean(y_true)),
        "mean_predicted": float(np.mean(y_pred_clipped)),
    }


def severity_band_report(y_true, y_pred):
    y_pred_clipped = np.maximum(0.0, y_pred)
    bands = [
        ("0_early_ontime_<15", (y_true < 15)),
        ("1_minor_15_30", (y_true >= 15) & (y_true < 30)),
        ("2_moderate_30_60", (y_true >= 30) & (y_true < 60)),
        ("3_severe_60_120", (y_true >= 60) & (y_true < 120)),
        ("4_extreme_>=120", (y_true >= 120)),
    ]
    rows = []
    for name, mask in bands:
        yt = y_true[mask]
        yp = y_pred_clipped[mask]
        rows.append({
            "severity_band": name,
            "count": int(mask.sum()),
            "pct_of_flights": float(mask.mean() * 100),
            "actual_mean_min": float(yt.mean()),
            "pred_mean_min": float(yp.mean()),
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "bias_min": float(np.mean(yp - yt)),
        })
    return pd.DataFrame(rows)


def main():
    print("=" * 65)
    print("AIRRECOVER AI — DELAY SEVERITY REGRESSION")
    print("=" * 65)

    X_q1, y_q1 = load_dataset("q1")
    X_q2, y_q2 = load_dataset("q2")
    X_q3, y_q3 = load_dataset("q3")

    val_rows = []
    for name, (est, dense) in build_models().items():
        pipe = Pipeline([("preprocessor", build_preprocessor(dense=dense)), ("regressor", est)])
        t0 = time.time()
        pipe.fit(X_q1, y_q1)
        sec = time.time() - t0
        preds = pipe.predict(X_q2)
        metrics = evaluate_predictions(y_q2.to_numpy(), preds)
        metrics["model"] = name
        metrics["training_seconds"] = round(sec, 2)
        val_rows.append(metrics)
        print(
            f"Q1->Q2 {name:24s} | MAE={metrics['mae']:.2f} | RMSE={metrics['rmse']:.2f} | "
            f"R2={metrics['r2']:.4f} | Bias={metrics['mean_bias']:+.2f} | {sec:.1f}s"
        )

    val_df = pd.DataFrame(val_rows).sort_values("rmse")
    val_df.to_csv(REPORT_DIR / "delay_regression_q2_validation.csv", index=False)

    best_name = val_df.iloc[0]["model"]
    print(f"\nSelected best model (lowest Q2 RMSE): {best_name}")

    # Final chronological fit on Q1+Q2, evaluate once on Q3 retrospective snapshot
    X_q12 = pd.concat([X_q1, X_q2], ignore_index=True)
    y_q12 = pd.concat([y_q1, y_q2], ignore_index=True)

    est, dense = build_models()[best_name]
    best_pipe = Pipeline([("preprocessor", build_preprocessor(dense=dense)), ("regressor", est)])
    t0 = time.time()
    best_pipe.fit(X_q12, y_q12)
    q12_sec = time.time() - t0

    q3_preds = best_pipe.predict(X_q3)
    q3_metrics = evaluate_predictions(y_q3.to_numpy(), q3_preds)
    q3_metrics["model"] = best_name
    q3_metrics["training_seconds"] = round(q12_sec, 2)
    pd.DataFrame([q3_metrics]).to_csv(REPORT_DIR / "delay_regression_q3_evaluation.csv", index=False)

    bands_df = severity_band_report(y_q3.to_numpy(), q3_preds)
    bands_df.to_csv(REPORT_DIR / "delay_regression_q3_severity_bands.csv", index=False)

    print("\nQ1+Q2 -> Q3 RETROSPECTIVE EVALUATION:")
    print(f"  MAE={q3_metrics['mae']:.2f} | RMSE={q3_metrics['rmse']:.2f} | R2={q3_metrics['r2']:.4f} | Bias={q3_metrics['mean_bias']:+.2f}")
    print("\nQ3 SEVERITY BAND PERFORMANCE:")
    print(bands_df.round(2).to_string(index=False))

    joblib.dump(best_pipe, MODEL_DIR / "best_delay_regressor.joblib")

    metadata = build_metadata(
        root=ROOT,
        model_name=best_name,
        target=TARGET,
        training_script="src/ml/train_delay_regressor.py",
        training_period="Q1+Q2 2025 (full)",
        validation_period="Q2 2025 (used for model-family selection by RMSE)",
        evaluation_period="Q3 2025 (single retrospective evaluation)",
        selected_configuration={"regressor": best_name},
        validation_metrics={
            "q2_model_comparison": val_rows,
            "q3_retrospective": q3_metrics,
        },
        random_seed=42,
        extra_notes=(
            "RELIABILITY WARNING: Q3 retrospective R^2 is approximately "
            "0.003 and Q2 validation R^2 is approximately 0.01 across all "
            "candidate models -- essentially no predictive value beyond "
            "the mean. This regressor's output (delay_severity_minutes in "
            "inference.py) is reported for visibility only and is "
            "explicitly excluded from operational risk-level derivation. "
            "Do not increase model complexity to chase a better R^2 on "
            "this target without new evidence that more signal exists in "
            "the available features."
        ),
    )
    schema = {
        "model_name": best_name,
        "target": TARGET,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": FEATURES,
        "notes": "Trained on Q1+Q2 operated flights; predictions clipped at 0.0 minutes at inference.",
        **metadata,
    }
    with open(MODEL_DIR / "feature_schema.json", "w") as f:
        json.dump(schema, f, indent=2, default=str)

    print(f"\nSaved model to {(MODEL_DIR / 'best_delay_regressor.joblib').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
