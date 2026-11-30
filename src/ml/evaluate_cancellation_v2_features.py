from pathlib import Path
import json
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.artifact_metadata import build_metadata  # noqa: E402

V2_DIR = ROOT / "data/processed/ml/cancellation_v2"
MODEL_DIR = ROOT / "models/cancellation_classification"
REPORT_DIR = ROOT / "reports/level_3/cancellation_v2"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Cancelled"
CATEGORICAL = ["Origin", "Dest"]

BASE_NO_CAL = [
    "day_of_week",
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

RAW_CANCEL_RATES = [
    "origin_cancel_rate_7d",
    "origin_cancel_rate_28d",
    "route_cancel_rate_7d",
    "route_cancel_rate_28d",
]

DENOM_AND_FLAGS = [
    "origin_sched_flights_7d",
    "origin_sched_flights_28d",
    "route_sched_flights_7d",
    "route_sched_flights_28d",
    "origin_has_history_7d",
    "route_has_history_7d",
]

SMOOTHED_RATES = [
    "origin_cancel_rate_7d_smooth",
    "origin_cancel_rate_28d_smooth",
    "route_cancel_rate_7d_smooth",
    "route_cancel_rate_28d_smooth",
]

SHORT_HORIZON_FEATURES = [
    "origin_cancel_rate_1d",
    "origin_cancel_rate_3d",
    "origin_delay_rate_1d",
    "origin_delay_rate_3d",
    "dest_cancel_rate_7d",
    "dest_delay_rate_7d",
    "dest_has_history_7d",
    "origin_sched_flights_day",
    "origin_sched_flights_hour",
]

CAPACITIES = [0.01, 0.02, 0.05, 0.10]


def add_bayesian_smoothed_rates(df, prior_rate, alpha):
    out = df.copy()
    pairs = [
        ("origin_cancelled_7d", "origin_sched_flights_7d", "origin_cancel_rate_7d_smooth"),
        ("origin_cancelled_28d", "origin_sched_flights_28d", "origin_cancel_rate_28d_smooth"),
        ("route_cancelled_7d", "route_sched_flights_7d", "route_cancel_rate_7d_smooth"),
        ("route_cancelled_28d", "route_sched_flights_28d", "route_cancel_rate_28d_smooth"),
    ]
    for num_col, den_col, dst_col in pairs:
        num = out[num_col].fillna(0.0)
        den = out[den_col].fillna(0.0)
        out[dst_col] = (num + alpha * prior_rate) / (den + alpha)
    return out


def build_pipeline(numeric_features, model_type):
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_type == "logreg":
        num_steps.append(("scaler", StandardScaler(with_mean=False)))

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(num_steps), numeric_features),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                ]),
                CATEGORICAL,
            ),
        ],
        sparse_threshold=1.0,
    )

    if model_type == "logreg":
        clf = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)
    elif model_type == "lgbm_reg":
        clf = LGBMClassifier(
            objective="binary",
            n_estimators=250,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=500,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    elif model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=100,
            random_state=42,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def top_k_metrics(y_true, probs, fraction):
    k = max(1, int(np.ceil(len(y_true) * fraction)))
    idx = np.argsort(probs)[-k:]
    selected = y_true.iloc[idx]
    return float(selected.mean()), float(selected.sum() / max(1, y_true.sum()))


def run_fold(exp_name, fold_name, tr, va, numeric_features, model_type, alpha=None):
    if alpha is not None:
        prior = float(tr[TARGET].mean())
        tr_use = add_bayesian_smoothed_rates(tr, prior, alpha)
        va_use = add_bayesian_smoothed_rates(va, prior, alpha)
    else:
        tr_use, va_use = tr, va

    cols = numeric_features + CATEGORICAL
    X_tr, y_tr = tr_use[cols], tr_use[TARGET].astype(int)
    X_va, y_va = va_use[cols], va_use[TARGET].astype(int)

    pipe = build_pipeline(numeric_features, model_type)
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    sec = time.time() - t0

    probs = pipe.predict_proba(X_va)[:, 1]
    row = {
        "experiment": exp_name,
        "model_type": model_type,
        "fold": fold_name,
        "pr_auc": float(average_precision_score(y_va, probs)),
        "roc_auc": float(roc_auc_score(y_va, probs)),
        "brier_score": float(brier_score_loss(y_va, probs)),
        "log_loss": float(log_loss(y_va, probs)),
        "training_seconds": round(sec, 2),
    }
    for frac in CAPACITIES:
        pct = int(frac * 100)
        p, r = top_k_metrics(y_va, probs, frac)
        row[f"p_at_{pct}pct"] = p
        row[f"r_at_{pct}pct"] = r
    return row


def main():
    q1 = pd.read_csv(V2_DIR / "cancellation_q1_v2.csv")
    q2 = pd.read_csv(V2_DIR / "cancellation_q2_v2.csv")
    q3 = pd.read_csv(V2_DIR / "cancellation_q3_v2.csv")

    q12 = pd.concat([q1, q2], ignore_index=True)
    q12["FlightDate"] = pd.to_datetime(q12["FlightDate"])
    q12["month_num"] = q12["FlightDate"].dt.month

    folds = [
        ("Jan-Feb -> Mar", q12[q12["month_num"] <= 2], q12[q12["month_num"] == 3]),
        ("Jan-Mar -> Apr", q12[q12["month_num"] <= 3], q12[q12["month_num"] == 4]),
        ("Jan-Apr -> May", q12[q12["month_num"] <= 4], q12[q12["month_num"] == 5]),
        ("Jan-May -> Jun", q12[q12["month_num"] <= 5], q12[q12["month_num"] == 6]),
    ]

    # Part 1: Feature ablations (4.3 & 4.4) using regularized LightGBM
    feature_exps = [
        ("1_raw_rates_only", BASE_NO_CAL + RAW_CANCEL_RATES, None),
        ("2_raw_plus_counts", BASE_NO_CAL + RAW_CANCEL_RATES + DENOM_AND_FLAGS, None),
        ("3_smooth_a10_counts", BASE_NO_CAL + SMOOTHED_RATES + DENOM_AND_FLAGS, 10),
        ("4_smooth_a30_counts", BASE_NO_CAL + SMOOTHED_RATES + DENOM_AND_FLAGS, 30),
        ("5_smooth_a100_counts", BASE_NO_CAL + SMOOTHED_RATES + DENOM_AND_FLAGS, 100),
        ("6_short_horizon_a30", BASE_NO_CAL + SMOOTHED_RATES + DENOM_AND_FLAGS + SHORT_HORIZON_FEATURES, 30),
    ]

    ablation_rows = []
    for exp_name, feats, alpha in feature_exps:
        print(f"\n[Feature Ablation] {exp_name} ({len(feats)} numeric)...")
        for fname, tr, va in folds:
            res = run_fold(exp_name, fname, tr, va, feats, "lgbm_reg", alpha=alpha)
            ablation_rows.append(res)
            print(f"  {fname:14s} | PR={res['pr_auc']:.4f} | ROC={res['roc_auc']:.4f} | P@5%={res['p_at_5pct']:.4f} | P@10%={res['p_at_10pct']:.4f}")

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(REPORT_DIR / "v2_feature_ablation_cv.csv", index=False)

    abl_sum = (
        abl_df.groupby("experiment", sort=False)
        .agg(
            mean_pr_auc=("pr_auc", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_p_at_5pct=("p_at_5pct", "mean"),
            mean_p_at_10pct=("p_at_10pct", "mean"),
            mean_r_at_10pct=("r_at_10pct", "mean"),
            mean_brier=("brier_score", "mean"),
            mean_log_loss=("log_loss", "mean"),
        )
        .reset_index()
    )
    abl_sum.to_csv(REPORT_DIR / "v2_feature_ablation_summary.csv", index=False)
    print("\n=== V2 FEATURE ABLATION SUMMARY (4 MONTHLY FOLDS) ===")
    print(abl_sum.round(5).to_string(index=False))

    # Select best feature set by mean_pr_auc
    best_exp = abl_sum.sort_values("mean_pr_auc", ascending=False).iloc[0]["experiment"]
    best_feats, best_alpha = dict((e[0], (e[1], e[2])) for e in feature_exps)[best_exp]
    print(f"\nSelected best feature set: {best_exp} (alpha={best_alpha})")

    # Part 2: Model comparison (4.5) on best feature set
    model_rows = []
    for mtype in ("logreg", "lgbm_reg", "random_forest"):
        print(f"\n[Model Comparison] {mtype}...")
        for fname, tr, va in folds:
            res = run_fold(best_exp, fname, tr, va, best_feats, mtype, alpha=best_alpha)
            model_rows.append(res)
            print(f"  {fname:14s} | PR={res['pr_auc']:.4f} | ROC={res['roc_auc']:.4f} | P@5%={res['p_at_5pct']:.4f} | P@10%={res['p_at_10pct']:.4f}")

    mod_df = pd.DataFrame(model_rows)
    mod_df.to_csv(REPORT_DIR / "v2_model_comparison_cv.csv", index=False)

    mod_sum = (
        mod_df.groupby("model_type", sort=False)
        .agg(
            mean_pr_auc=("pr_auc", "mean"),
            median_pr_auc=("pr_auc", "median"),
            std_pr_auc=("pr_auc", "std"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_p_at_1pct=("p_at_1pct", "mean"),
            mean_p_at_5pct=("p_at_5pct", "mean"),
            mean_p_at_10pct=("p_at_10pct", "mean"),
            mean_r_at_10pct=("r_at_10pct", "mean"),
            mean_brier=("brier_score", "mean"),
            mean_log_loss=("log_loss", "mean"),
        )
        .reset_index()
    )
    mod_sum.to_csv(REPORT_DIR / "v2_model_comparison_summary.csv", index=False)
    print("\n=== V2 MODEL COMPARISON SUMMARY (4 MONTHLY FOLDS) ===")
    print(mod_sum.round(5).to_string(index=False))

    best_mtype = mod_sum.sort_values("mean_pr_auc", ascending=False).iloc[0]["model_type"]
    print(f"\nSelected final cancellation model: {best_mtype}")

    # Part 3: Final chronological fit on Q1+Q2, single retrospective evaluation on Q3
    prior_q12 = float(q12[TARGET].mean())
    if best_alpha is not None:
        q12_use = add_bayesian_smoothed_rates(q12, prior_q12, best_alpha)
        q3_use = add_bayesian_smoothed_rates(q3, prior_q12, best_alpha)
    else:
        q12_use, q3_use = q12, q3

    cols = best_feats + CATEGORICAL
    final_pipe = build_pipeline(best_feats, best_mtype)
    t0 = time.time()
    final_pipe.fit(q12_use[cols], q12_use[TARGET].astype(int))
    q12_sec = time.time() - t0

    q3_probs = final_pipe.predict_proba(q3_use[cols])[:, 1]
    y_q3 = q3_use[TARGET].astype(int)

    q3_res = {
        "model_type": best_mtype,
        "feature_set": best_exp,
        "alpha": best_alpha,
        "prior_rate_q1_q2": prior_q12,
        "q3_base_rate": float(y_q3.mean()),
        "pr_auc": float(average_precision_score(y_q3, q3_probs)),
        "roc_auc": float(roc_auc_score(y_q3, q3_probs)),
        "brier_score": float(brier_score_loss(y_q3, q3_probs)),
        "log_loss": float(log_loss(y_q3, q3_probs)),
        "training_seconds": round(q12_sec, 2),
    }
    for frac in CAPACITIES:
        pct = int(frac * 100)
        p, r = top_k_metrics(y_q3, q3_probs, frac)
        q3_res[f"p_at_{pct}pct"] = p
        q3_res[f"r_at_{pct}pct"] = r

    pd.DataFrame([q3_res]).to_csv(REPORT_DIR / "v2_final_q3_snapshot.csv", index=False)
    print("\n=== FINAL Q1+Q2 -> Q3 RETROSPECTIVE SNAPSHOT ===")
    for k, v in q3_res.items():
        print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")

    joblib.dump(final_pipe, MODEL_DIR / "best_cancellation_classifier.joblib")

    # Model/feature-set selection above uses only chronological CV folds
    # inside Q1+Q2 (mean_pr_auc across the 4 monthly folds); Q3 is used
    # exclusively for the single retrospective snapshot recorded in
    # q3_res, consistent with the project's evaluation-limitation
    # requirement that Q3 must not drive selection.
    metadata = build_metadata(
        root=ROOT,
        model_name=best_mtype,
        target=TARGET,
        training_script="src/ml/evaluate_cancellation_v2_features.py",
        training_period="Q1+Q2 2025 (full, for final fit)",
        validation_period="Q1+Q2 2025, 4 chronological monthly folds (Jan-Feb->Mar ... Jan-May->Jun); used for feature-set and model-type selection",
        evaluation_period="Q3 2025 (single retrospective snapshot)",
        selected_configuration={
            "model_type": best_mtype,
            "feature_set": best_exp,
            "smoothing_alpha": best_alpha,
        },
        validation_metrics={
            "cv_feature_ablation_summary": abl_sum.to_dict(orient="records"),
            "cv_model_comparison_summary": mod_sum.to_dict(orient="records"),
            "q3_retrospective": q3_res,
        },
        random_seed=42,
        extra_notes=(
            "Low-confidence risk signal (~0.025-0.045 PR-AUC on BTS "
            "schedule+history alone); not a deterministic cancellation "
            "trigger. Ranking/precision@K metrics are more meaningful "
            "than a fixed decision threshold for this model."
        ),
    )
    schema = {
        "model_type": best_mtype,
        "feature_set": best_exp,
        "target": TARGET,
        "numeric_features": best_feats,
        "categorical_features": CATEGORICAL,
        "all_features": cols,
        "smoothing": {"alpha": best_alpha, "prior_rate": prior_q12},
        "confidence_note": "Low-confidence risk signal (~0.025-0.045 PR-AUC on BTS schedule+history alone); not a deterministic cancellation trigger.",
        **metadata,
    }
    with open(MODEL_DIR / "feature_schema.json", "w") as f:
        json.dump(schema, f, indent=2, default=str)
    print(f"\nSaved best cancellation model to {(MODEL_DIR / 'best_cancellation_classifier.joblib').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
