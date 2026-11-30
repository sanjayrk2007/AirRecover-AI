import argparse
import json
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DELAY_CLF_PATH = ROOT / "models/delay_classification/best_delay_classifier.joblib"
DEFAULT_DELAY_REG_PATH = ROOT / "models/delay_regression/best_delay_regressor.joblib"
DEFAULT_DELAY_REG_SCHEMA = ROOT / "models/delay_regression/feature_schema.json"
DEFAULT_CANCEL_CLF_PATH = ROOT / "models/cancellation_classification/best_cancellation_classifier.joblib"
DEFAULT_CANCEL_SCHEMA = ROOT / "models/cancellation_classification/feature_schema.json"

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


def _derive_risk_level(delay_prob: float, severity_min: float) -> str:
    if delay_prob >= 0.60 or severity_min >= 45.0:
        return "HIGH"
    if delay_prob >= 0.35 or severity_min >= 20.0:
        return "MODERATE"
    return "LOW"


class DisruptionPredictor:
    """Unified inference engine combining delay classification, delay severity regression, and cancellation risk."""

    def __init__(
        self,
        delay_clf_path: Path = DEFAULT_DELAY_CLF_PATH,
        delay_reg_path: Path = DEFAULT_DELAY_REG_PATH,
        delay_reg_schema_path: Path = DEFAULT_DELAY_REG_SCHEMA,
        cancel_clf_path: Path = DEFAULT_CANCEL_CLF_PATH,
        cancel_schema_path: Path = DEFAULT_CANCEL_SCHEMA,
    ):
        self.delay_clf = joblib.load(delay_clf_path)
        self.delay_reg = joblib.load(delay_reg_path)
        self.cancel_clf = joblib.load(cancel_clf_path)

        with open(delay_reg_schema_path) as f:
            self.delay_reg_schema = json.load(f)
        with open(cancel_schema_path) as f:
            self.cancel_schema = json.load(f)

        self.delay_features = list(getattr(self.delay_clf.named_steps["preprocessor"], "feature_names_in_", DELAY_MODEL_FEATURES))
        self.reg_features = list(self.delay_reg_schema["all_features"])
        self.cancel_features = list(self.cancel_schema["all_features"])
        self.cancel_smoothing = self.cancel_schema.get("smoothing", {})

        self.model_versions = {
            "delay_classifier": type(list(self.delay_clf.named_steps.values())[-1]).__name__,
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
                "delay_severity_minutes": round(sm, 2),
                "cancellation_probability": round(cp, 5),
                "risk_level": _derive_risk_level(dp, sm),
                "model_versions": self.model_versions,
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
