import argparse
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DELAY_CLF_PATH = ROOT / "models/delay_classification/best_delay_classifier.joblib"
DEFAULT_CALIBRATED_DELAY_CLF_PATH = ROOT / "models/delay_classification/calibrated_delay_classifier.joblib"
DEFAULT_CALIBRATED_DELAY_SCHEMA = ROOT / "models/delay_classification/calibrated_feature_schema.json"
DEFAULT_DELAY_REG_PATH = ROOT / "models/delay_regression/best_delay_regressor.joblib"
DEFAULT_DELAY_REG_SCHEMA = ROOT / "models/delay_regression/feature_schema.json"
DEFAULT_CANCEL_CLF_PATH = ROOT / "models/cancellation_classification/best_cancellation_classifier.joblib"
DEFAULT_CANCEL_SCHEMA = ROOT / "models/cancellation_classification/feature_schema.json"

# Fallback threshold used ONLY when no calibrated/validated threshold
# metadata is available (e.g. build_calibrated_delay_classifier.py has
# not been run yet in this environment). This is intentionally
# conservative and clearly labeled as provisional everywhere it is
# used -- it must never be confused with a validated operating
# threshold selected on Q2 data.
PROVISIONAL_UNVALIDATED_THRESHOLD = 0.50

DELAY_MODEL_FEATURES = [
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
    "Origin",
    "Dest",
]


def _apply_cancellation_smoothing(df: pd.DataFrame, smoothing: dict[str, Any]) -> pd.DataFrame:
    alpha = smoothing.get("alpha")
    prior = smoothing.get("prior_rate")
    if alpha is None or prior is None:
        return df

    out = df.copy()
    pairs = [
        ("origin_cancelled_7d", "origin_sched_flights_7d", "origin_cancel_rate_7d_smooth"),
        ("origin_cancelled_28d", "origin_sched_flights_28d", "origin_cancel_rate_28d_smooth"),
        ("route_cancelled_7d", "route_sched_flights_7d", "route_cancel_rate_7d_smooth"),
        ("route_cancelled_28d", "route_sched_flights_28d", "route_cancel_rate_28d_smooth"),
    ]
    for num_col, den_col, dst_col in pairs:
        if dst_col not in out.columns and num_col in out.columns and den_col in out.columns:
            num = pd.to_numeric(out[num_col], errors="coerce").fillna(0.0)
            den = pd.to_numeric(out[den_col], errors="coerce").fillna(0.0)
            out[dst_col] = (num + float(alpha) * float(prior)) / (den + float(alpha))
    return out


def _derive_risk_level(delay_prob: float, delay_threshold: float) -> str:
    """Risk level derived ONLY from the (calibrated, where available)
    binary delay probability against a validated threshold.

    Earlier versions of this function also folded in the delay
    regression's predicted minutes (Q3 R^2 ~ 0.003 -- effectively no
    predictive value, see reports/level_3/delay_regression/). Mixing a
    near-noise regression estimate into the same rule as a
    discriminative classifier probability made the combined rule's
    behavior impossible to reason about and let the regression quietly
    push flights into HIGH/MODERATE on numbers that are not
    trustworthy. Regression output is still returned by predict_batch
    for transparency, but it is explicitly excluded from risk-level
    derivation -- see PHASE_C / PHASE_E notes in
    reports/level_3/ml_completion_patch_report.md.
    """
    if delay_prob >= delay_threshold:
        return "HIGH"
    if delay_prob >= delay_threshold * 0.6:
        return "MODERATE"
    return "LOW"


class DisruptionPredictor:
    """Unified inference engine combining delay classification, delay
    severity regression (reported only, not used for risk), and
    cancellation risk.

    Prediction output contract (see docs/level_3_ml_documentation.md):
      - delay_probability: float in [0, 1]. Calibrated if a calibrated
        artifact is loaded (see `calibrated` / `delay_threshold_source`),
        otherwise raw classifier output.
      - delay_prediction: bool, delay_probability >= delay_threshold.
      - delay_threshold: the threshold actually used.
      - delay_threshold_source: "q1q2_holdout_validated" when a
        validated threshold from build_calibrated_delay_classifier.py
        metadata was used, or "provisional_unvalidated" when falling
        back to PROVISIONAL_UNVALIDATED_THRESHOLD because no validated
        threshold metadata was found.
      - delay_severity_minutes: regression point estimate, reported for
        visibility only. NOT used to derive risk_level or
        delay_prediction (see `_derive_risk_level`). Treat as
        low-reliability (Q3 R^2 ~ 0.003).
      - cancellation_probability: low-confidence risk signal, never a
        deterministic trigger (see warnings).
      - risk_level: LOW/MODERATE/HIGH, derived only from
        delay_probability vs delay_threshold.
      - model_versions / calibrated / delay_threshold_source: enough
        metadata to tell which artifacts produced this prediction.
    """

    def __init__(
        self,
        delay_clf_path: Path = DEFAULT_DELAY_CLF_PATH,
        calibrated_delay_clf_path: Path = DEFAULT_CALIBRATED_DELAY_CLF_PATH,
        calibrated_delay_schema_path: Path = DEFAULT_CALIBRATED_DELAY_SCHEMA,
        delay_reg_path: Path = DEFAULT_DELAY_REG_PATH,
        delay_reg_schema_path: Path = DEFAULT_DELAY_REG_SCHEMA,
        cancel_clf_path: Path = DEFAULT_CANCEL_CLF_PATH,
        cancel_schema_path: Path = DEFAULT_CANCEL_SCHEMA,
    ):
        self.calibrated = False
        self.delay_threshold_source = "provisional_unvalidated"
        self.delay_threshold = PROVISIONAL_UNVALIDATED_THRESHOLD

        if calibrated_delay_clf_path.exists() and calibrated_delay_schema_path.exists():
            self.delay_clf = joblib.load(calibrated_delay_clf_path)
            with open(calibrated_delay_schema_path) as f:
                calibrated_schema = json.load(f)
            threshold = calibrated_schema.get("selected_threshold")
            if threshold is not None:
                self.calibrated = calibrated_schema.get("calibration_method") not in (None, "raw")
                self.delay_threshold = float(threshold)
                self.delay_threshold_source = "q1q2_holdout_validated"
            self._delay_model_name = calibrated_schema.get("model_name", "unknown")
        else:
            # Fall back to the uncalibrated, unvalidated-threshold model.
            # This path is explicitly labeled in every prediction's
            # warnings so callers cannot mistake it for a validated
            # deployment.
            self.delay_clf = joblib.load(delay_clf_path)
            self._delay_model_name = type(list(self.delay_clf.named_steps.values())[-1]).__name__

        self.delay_reg = joblib.load(delay_reg_path)
        self.cancel_clf = joblib.load(cancel_clf_path)

        with open(delay_reg_schema_path) as f:
            self.delay_reg_schema = json.load(f)
        with open(cancel_schema_path) as f:
            self.cancel_schema = json.load(f)

        self.delay_features = list(
            getattr(getattr(self.delay_clf, "named_steps", {}).get("preprocessor"), "feature_names_in_", DELAY_MODEL_FEATURES)
        ) if hasattr(self.delay_clf, "named_steps") else DELAY_MODEL_FEATURES
        self.reg_features = list(self.delay_reg_schema["all_features"])
        self.cancel_features = list(self.cancel_schema["all_features"])
        self.cancel_smoothing = self.cancel_schema.get("smoothing", {})

        self.model_versions = {
            "delay_classifier": self._delay_model_name,
            "delay_regressor": self.delay_reg_schema.get("model_name", "unknown"),
            "cancellation_classifier": self.cancel_schema.get("model_type", "unknown"),
        }

    def _prepare_and_validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        work = _apply_cancellation_smoothing(df, self.cancel_smoothing)
        required = sorted(set(self.delay_features) | set(self.reg_features) | set(self.cancel_features))
        missing = [c for c in required if c not in work.columns]
        if missing:
            # Missing required features are rejected explicitly rather
            # than silently imputed or treated as a "no risk" input --
            # an unscoreable flight must never be presented as a
            # low-risk one.
            raise ValueError(f"Missing required input features: {missing}")

        warnings_list: list[str] = []
        known_cols = set(required) | {
            "flight_id", "FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline",
            "CRSDepTime", "CRSArrTime", "DepDel15", "DepDelayMinutes", "Cancelled",
            "origin_cancelled_7d", "origin_cancelled_28d", "route_cancelled_7d", "route_cancelled_28d",
        }
        extra = sorted(set(work.columns) - known_cols)
        if extra:
            warnings_list.append(f"Ignored {len(extra)} unexpected column(s): {extra[:5]}")

        warnings_list.append(
            "cancellation_probability is a low-confidence risk signal on BTS schedule+history data; "
            "do not treat as a deterministic cancellation trigger."
        )
        warnings_list.append(
            "delay_severity_minutes is a regression point estimate with very weak retrospective "
            "performance (Q3 R^2 ~ 0.003); it is reported for visibility only and is NOT used to "
            "derive risk_level or delay_prediction."
        )
        if self.delay_threshold_source == "provisional_unvalidated":
            warnings_list.append(
                "No validated delay-probability threshold was found "
                "(models/delay_classification/calibrated_feature_schema.json missing). "
                f"Using an unvalidated provisional threshold ({self.delay_threshold}); "
                "run src/ml/build_calibrated_delay_classifier.py to produce a validated one."
            )
        return work, warnings_list

    def predict_batch(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        work, base_warnings = self._prepare_and_validate(df)

        delay_probs = self.delay_clf.predict_proba(work[self.delay_features])[:, 1]
        delay_mins = np.maximum(0.0, self.delay_reg.predict(work[self.reg_features]))
        cancel_probs = self.cancel_clf.predict_proba(work[self.cancel_features])[:, 1]

        results = []
        for i in range(len(work)):
            row = work.iloc[i]
            if "flight_id" in work.columns:
                fid = str(row["flight_id"])
            elif {"FlightDate", "Flight_Number_Reporting_Airline", "Origin", "Dest"}.issubset(work.columns):
                fid = f"{row['FlightDate']}_{row['Flight_Number_Reporting_Airline']}_{row['Origin']}-{row['Dest']}"
            else:
                fid = f"row_{i}"

            dp = float(delay_probs[i])
            sm = float(delay_mins[i])
            cp = float(cancel_probs[i])

            results.append({
                "flight_id": fid,
                "delay_probability": round(dp, 5),
                "delay_prediction": bool(dp >= self.delay_threshold),
                "delay_threshold": self.delay_threshold,
                "delay_threshold_source": self.delay_threshold_source,
                "delay_severity_minutes": round(sm, 2),
                "cancellation_probability": round(cp, 5),
                "risk_level": _derive_risk_level(dp, self.delay_threshold),
                "model_versions": self.model_versions,
                "calibrated": self.calibrated,
                "warnings": list(base_warnings),
            })
        return results

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        return self.predict_batch(pd.DataFrame([record]))[0]


def main():
    parser = argparse.ArgumentParser(description="AirRecover AI Unified Disruption Inference CLI")
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "data/processed/ml/cancellation_v2/cancellation_q3_v2.csv",
        help="Path to input CSV with flight features.",
    )
    parser.add_argument("--limit", type=int, default=5, help="Number of rows to score.")
    args = parser.parse_args()

    df = pd.read_csv(args.input, nrows=args.limit)
    predictor = DisruptionPredictor()
    preds = predictor.predict_batch(df)
    print(json.dumps(preds, indent=2))


if __name__ == "__main__":
    main()
