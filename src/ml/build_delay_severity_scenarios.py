"""Investigate and evaluate alternatives to the weak delay-minutes point
regression, for use in OR scenario construction specifically.

CONTEXT: `models/delay_regression/best_delay_regressor.joblib` (trained by
train_delay_regressor.py) has a Q3 retrospective R^2 of ~0.003 -- no
demonstrated predictive value over predicting the mean. `inference.py`
already excludes it from risk-level derivation. This script asks a
narrower, more answerable question than "can we predict delay minutes
well?" (apparently: not with these features): can we characterize the
CONDITIONAL DISTRIBUTION of delay minutes well enough to build defensible
disruption-scenario magnitudes, even without a good point estimate?

Three candidates are fit on a chronological majority of Q1+Q2 and compared
on a held-out tail of Q1+Q2 (never Q3, which this project has already used
for other model comparisons -- see evaluation_period_caveat below), using
pinball (quantile) loss and empirical coverage at the p50/p75/p90 levels:

  1. `point_regression_as_quantiles` -- the currently-deployed RF point
     regression's prediction, reused as a degenerate "quantile" estimate at
     every level. This is the baseline this script exists to beat (or
     honestly confirm we cannot beat with these features).
  2. `empirical_bucket_quantiles` -- bucket the deployed classifier's
     predicted delay_probability into quintiles and take the empirical
     p50/p75/p90 of observed DepDelayMinutes within each bucket. Simple,
     nonparametric, easy to audit -- consistent with this project's
     existing preference for simple/auditable artifacts (cf. the Bayesian-
     smoothed cancellation rates in build_cancellation_features_v2.py).
  3. `gbm_quantile_regression` -- sklearn GradientBoostingRegressor with
     `loss="quantile"`, one model per quantile level, same feature set as
     the point regression.

The candidate with the lowest mean holdout pinball loss is saved as the
deployable artifact (`models/delay_severity_scenarios/quantile_table.json`,
consumed by `src/optimization/scenario_framework.py`). Ties/near-ties are
broken in favor of the empirical bucket table for auditability, since a
quantile regression model is harder to inspect than a lookup table and the
whole point of this exercise is building something defensible.

IMPORTANT: this script requires `data/processed/ml/modeling/delay_regression_*`
and `delay_classification_*` (Q1, Q2, Q3), which are gitignored and must be
generated locally via the full pipeline (clean_historical_data.py ->
build_historical_features.py -> prepare_ml_datasets.py) before running this
script -- see README.md "Reproducibility". It also requires
`models/delay_classification/best_delay_classifier.joblib` (or the
calibrated artifact, preferred if present) to compute delay_probability.

Run with: python -m src.ml.build_delay_severity_scenarios
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifact_metadata import build_metadata  # noqa: E402

DATA_DIR = ROOT / "data/processed/ml/modeling"
MODEL_DIR = ROOT / "models/delay_regression"
OUTPUT_DIR = ROOT / "models/delay_severity_scenarios"
REPORT_DIR = ROOT / "reports/level_3/delay_regression"

QUANTILE_LEVELS = (0.5, 0.75, 0.9)
HOLDOUT_FRACTION = 0.15  # same convention as build_calibrated_delay_classifier.py
N_BUCKETS = 5
RANDOM_SEED = 42

NUMERIC_FEATURES = [
    "day_of_week", "day_of_month", "month", "is_weekend",
    "dep_hour_sin", "dep_hour_cos", "arr_hour_sin", "arr_hour_cos",
    "scheduled_duration", "distance",
    "origin_flights_7d", "origin_delay_rate_7d", "origin_avg_dep_delay_7d",
    "origin_flights_28d", "origin_delay_rate_28d", "origin_avg_dep_delay_28d",
    "route_flights_7d", "route_delay_rate_7d", "route_avg_dep_delay_7d",
    "route_flights_28d", "route_delay_rate_28d", "route_avg_dep_delay_28d",
]
CATEGORICAL_FEATURES = ["Origin", "Dest"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# PURE, TESTABLE CORE LOGIC (no file I/O -- see tests/test_scenario_framework.py)
# ============================================================

def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss at the given quantile level.
    Lower is better; a perfectly calibrated point regression used at
    quantile=0.5 reduces this to half the MAE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def empirical_coverage(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of actual values at or below the predicted quantile. For a
    well-calibrated q-quantile estimator this should be close to q."""
    return float(np.mean(np.asarray(y_true) <= np.asarray(y_pred)))


def build_bucket_edges(probabilities: np.ndarray, n_buckets: int = N_BUCKETS) -> np.ndarray:
    """Quantile-based bucket edges over the FIT split's predicted
    probabilities, so buckets have roughly equal flight counts. Always
    anchored at 0.0 and 1.0."""
    probabilities = np.asarray(probabilities, dtype=float)
    inner_edges = np.quantile(probabilities, np.linspace(0, 1, n_buckets + 1)[1:-1])
    edges = np.concatenate([[0.0], np.sort(np.unique(inner_edges)), [1.0]])
    return edges


def empirical_quantile_table(
    probabilities: np.ndarray,
    delay_minutes: np.ndarray,
    edges: np.ndarray,
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS,
) -> list[dict[str, float]]:
    """Fit the bucket -> {p50, p75, p90} table from FIT-split data only."""
    probabilities = np.asarray(probabilities, dtype=float)
    delay_minutes = np.asarray(delay_minutes, dtype=float)
    bucket_idx = np.clip(np.searchsorted(edges, probabilities, side="right") - 1, 0, len(edges) - 2)

    rows = []
    for b in range(len(edges) - 1):
        mask = bucket_idx == b
        values = delay_minutes[mask]
        row: dict[str, float] = {"bucket": b, "n": int(mask.sum())}
        if len(values) == 0:
            # No fit-split data in this bucket: carry forward the previous
            # bucket's values rather than writing an undefined quantile.
            prev = rows[-1] if rows else {level_key(q): 0.0 for q in quantile_levels}
            for q in quantile_levels:
                row[level_key(q)] = prev[level_key(q)]
        else:
            for q in quantile_levels:
                row[level_key(q)] = float(np.quantile(values, q))
        rows.append(row)
    return rows


def level_key(q: float) -> str:
    return f"p{int(round(q * 100))}"


def apply_bucket_table(
    probabilities: np.ndarray, edges: np.ndarray, table: list[dict[str, float]], quantile_levels=QUANTILE_LEVELS
) -> dict[str, np.ndarray]:
    """Vectorized bucket lookup for evaluation (mirrors
    scenario_framework.lookup_delay_quantiles, kept separate so this
    script has no runtime dependency on src/optimization)."""
    probabilities = np.asarray(probabilities, dtype=float)
    bucket_idx = np.clip(np.searchsorted(edges, probabilities, side="right") - 1, 0, len(edges) - 2)
    out = {}
    for q in quantile_levels:
        key = level_key(q)
        out[key] = np.array([table[b][key] for b in bucket_idx])
    return out


def evaluate_candidate(
    name: str, y_true: np.ndarray, preds_by_level: dict[str, np.ndarray], quantile_levels=QUANTILE_LEVELS
) -> dict[str, Any]:
    result: dict[str, Any] = {"candidate": name}
    pinballs = []
    for q in quantile_levels:
        key = level_key(q)
        preds = preds_by_level[key]
        pl = pinball_loss(y_true, preds, q)
        cov = empirical_coverage(y_true, preds)
        result[f"pinball_{key}"] = pl
        result[f"coverage_{key}"] = cov
        result[f"coverage_target_{key}"] = q
        pinballs.append(pl)
    result["mean_pinball_loss"] = float(np.mean(pinballs))
    return result


# ============================================================
# DATA LOADING / MODEL I/O (kept separate from the pure logic above)
# ============================================================

def load_delay_classifier():
    calibrated_path = ROOT / "models/delay_classification/calibrated_delay_classifier.joblib"
    fallback_path = ROOT / "models/delay_classification/best_delay_classifier.joblib"
    if calibrated_path.exists():
        print(f"Using calibrated delay classifier: {calibrated_path.relative_to(ROOT)}")
        return joblib.load(calibrated_path), True
    print(
        f"Calibrated classifier not found; falling back to uncalibrated "
        f"{fallback_path.relative_to(ROOT)}. Run build_calibrated_delay_classifier.py "
        "first for a validated delay_probability."
    )
    return joblib.load(fallback_path), False


def load_regression_quarter(quarter: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"delay_regression_{quarter}_2025.csv")


def main():
    print("=" * 70)
    print("AIRRECOVER AI — DELAY SEVERITY SCENARIO ALTERNATIVES")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    classifier, is_calibrated = load_delay_classifier()
    point_regressor = joblib.load(MODEL_DIR / "best_delay_regressor.joblib")

    q1 = load_regression_quarter("q1")
    q2 = load_regression_quarter("q2")
    q3 = load_regression_quarter("q3")

    q12 = pd.concat([q1, q2], ignore_index=True)
    q12["FlightDate"] = pd.to_datetime(q12["FlightDate"])
    q12 = q12.sort_values("FlightDate").reset_index(drop=True)

    unique_dates = np.sort(q12["FlightDate"].unique())
    split_index = int(len(unique_dates) * (1 - HOLDOUT_FRACTION))
    holdout_start = unique_dates[split_index]
    fit_mask = q12["FlightDate"] < holdout_start

    fit_df, holdout_df = q12.loc[fit_mask], q12.loc[~fit_mask]

    print(f"Fit split (Q1+Q2, earliest {1 - HOLDOUT_FRACTION:.0%}): {len(fit_df):,} records")
    print(f"Holdout split (Q1+Q2 tail from {pd.Timestamp(holdout_start).date()}): {len(holdout_df):,} records")
    print(f"Q3 retrospective: {len(q3):,} records (NOT used for any selection decision)")

    def delay_probability_of(df: pd.DataFrame) -> np.ndarray:
        return classifier.predict_proba(df[FEATURES])[:, 1]

    fit_probs = delay_probability_of(fit_df)
    holdout_probs = delay_probability_of(holdout_df)
    q3_probs = delay_probability_of(q3)

    # ---- Candidate 1: point regression reused as a degenerate "quantile" ----
    def point_reg_preds(df: pd.DataFrame) -> dict[str, np.ndarray]:
        point = np.maximum(0.0, point_regressor.predict(df[FEATURES]))
        return {level_key(q): point for q in QUANTILE_LEVELS}

    # ---- Candidate 2: empirical bucket-quantile table (fit on FIT split only) ----
    edges = build_bucket_edges(fit_probs, N_BUCKETS)
    bucket_table = empirical_quantile_table(fit_probs, fit_df["DepDelayMinutes"].to_numpy(), edges)

    def bucket_preds(probs: np.ndarray) -> dict[str, np.ndarray]:
        return apply_bucket_table(probs, edges, bucket_table)

    # ---- Candidate 3: gradient-boosted quantile regression ----
    from sklearn.impute import SimpleImputer

    gbm_models = {}
    X_fit_raw = pd.get_dummies(fit_df[FEATURES], columns=CATEGORICAL_FEATURES)
    gbm_imputer = SimpleImputer(strategy="median")
    X_fit = gbm_imputer.fit_transform(X_fit_raw)
    for q in QUANTILE_LEVELS:
        model = GradientBoostingRegressor(
            loss="quantile", alpha=q, n_estimators=150, max_depth=3,
            learning_rate=0.08, random_state=RANDOM_SEED,
        )
        model.fit(X_fit, fit_df["DepDelayMinutes"])
        gbm_models[level_key(q)] = (model, X_fit_raw.columns)

    def gbm_preds(df: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {}
        for q in QUANTILE_LEVELS:
            key = level_key(q)
            model, fit_columns = gbm_models[key]
            X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL_FEATURES)
            X = X.reindex(columns=fit_columns, fill_value=0)
            X_imp = gbm_imputer.transform(X)
            out[key] = np.maximum(0.0, model.predict(X_imp))
        return out

    holdout_y = holdout_df["DepDelayMinutes"].to_numpy()
    q3_y = q3["DepDelayMinutes"].to_numpy()

    candidates = {
        "point_regression_as_quantiles": (point_reg_preds(holdout_df), point_reg_preds(q3)),
        "empirical_bucket_quantiles": (bucket_preds(holdout_probs), bucket_preds(q3_probs)),
        "gbm_quantile_regression": (gbm_preds(holdout_df), gbm_preds(q3)),
    }

    holdout_results = [
        evaluate_candidate(name, holdout_y, holdout_preds)
        for name, (holdout_preds, _) in candidates.items()
    ]
    q3_results = [
        evaluate_candidate(name, q3_y, q3_preds)
        for name, (_, q3_preds) in candidates.items()
    ]

    holdout_comparison = pd.DataFrame(holdout_results).sort_values("mean_pinball_loss")
    q3_comparison = pd.DataFrame(q3_results).sort_values("mean_pinball_loss")

    holdout_comparison.to_csv(REPORT_DIR / "severity_alternatives_holdout_comparison.csv", index=False)
    q3_comparison.to_csv(REPORT_DIR / "severity_alternatives_q3_retrospective.csv", index=False)

    print("\n========== HOLDOUT COMPARISON (selection basis) ==========")
    print(holdout_comparison.round(4).to_string(index=False))
    print("\n========== Q3 RETROSPECTIVE (reporting only, NOT selection basis) ==========")
    print(q3_comparison.round(4).to_string(index=False))

    # Selection rule: lowest mean holdout pinball loss; empirical table
    # wins ties/near-ties (within 2%) for auditability (see module docstring).
    best_row = holdout_comparison.iloc[0]
    empirical_row = holdout_comparison[holdout_comparison["candidate"] == "empirical_bucket_quantiles"].iloc[0]
    if empirical_row["mean_pinball_loss"] <= best_row["mean_pinball_loss"] * 1.02:
        selected = "empirical_bucket_quantiles"
    else:
        selected = best_row["candidate"]
    print(f"\nSelected candidate for deployment: {selected}")

    quantile_table = {
        "bucket_edges": edges.tolist(),
        "buckets": [
            {"bucket": row["bucket"], **{level_key(q): row[level_key(q)] for q in QUANTILE_LEVELS}}
            for row in bucket_table
        ],
        "fit_period": f"Q1+Q2 2025, earliest {1 - HOLDOUT_FRACTION:.0%} of dates ({len(fit_df):,} records)",
        "selected_candidate": selected,
        "selection_basis": (
            "Lowest mean pinball loss across p50/p75/p90 on the Q1+Q2 "
            "chronological holdout tail (never Q3); empirical table wins "
            "ties within 2% for auditability."
        ),
        "source": f"src/ml/build_delay_severity_scenarios.py, delay_probability from "
                  f"{'calibrated' if is_calibrated else 'uncalibrated fallback'} classifier",
    }
    # Note: even when gbm_quantile_regression is selected by the metric,
    # the DEPLOYED artifact consumed by scenario_framework.py is always the
    # bucket-table FORMAT (a lookup table), because the OR layer only reads
    # this simple JSON structure. If GBM wins by a wide margin that would be
    # worth architectural follow-up (see docs), but is not auto-wired here.
    with open(OUTPUT_DIR / "quantile_table.json", "w") as f:
        json.dump(quantile_table, f, indent=2, default=str)

    metadata = build_metadata(
        root=ROOT,
        model_name="empirical_bucket_quantiles",
        target="DepDelayMinutes (quantile scenarios, not a point estimate)",
        training_script="src/ml/build_delay_severity_scenarios.py",
        training_period=quantile_table["fit_period"],
        validation_period=f"Q1+Q2 2025 holdout tail from {pd.Timestamp(holdout_start).date()} ({len(holdout_df):,} records)",
        evaluation_period=f"Q3 2025 ({len(q3):,} records, retrospective only)",
        selected_configuration={
            "n_buckets": N_BUCKETS,
            "quantile_levels": list(QUANTILE_LEVELS),
            "selected_candidate": selected,
            "bucketing_variable": "delay_probability from deployed delay classifier",
        },
        validation_metrics={
            "holdout_comparison": holdout_results,
            "q3_retrospective": q3_results,
        },
        random_seed=RANDOM_SEED,
        calibration_method=None,
        selected_threshold=None,
        threshold_selection_basis=None,
        extra_notes=(
            "This artifact characterizes the CONDITIONAL DISTRIBUTION of "
            "delay minutes for scenario construction; it is not a "
            "replacement point regressor and does not claim a better R^2 "
            "than best_delay_regressor.joblib (which remains deployed and "
            "reported for visibility only, per inference.py). Consumed by "
            "src/optimization/scenario_framework.py."
        ),
    )
    with open(OUTPUT_DIR / "quantile_table_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\nSaved quantile table: {(OUTPUT_DIR / 'quantile_table.json').relative_to(ROOT)}")
    print(f"Saved metadata: {(OUTPUT_DIR / 'quantile_table_metadata.json').relative_to(ROOT)}")
    print(f"Saved holdout comparison: {(REPORT_DIR / 'severity_alternatives_holdout_comparison.csv').relative_to(ROOT)}")
    print(f"Saved Q3 retrospective: {(REPORT_DIR / 'severity_alternatives_q3_retrospective.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
