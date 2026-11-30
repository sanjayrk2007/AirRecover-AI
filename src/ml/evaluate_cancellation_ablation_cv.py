from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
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
DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/cancellation_v2"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Cancelled"
CATEGORICAL = ["Origin", "Dest"]

BASE_NUMERIC = [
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

CAPACITIES = [0.01, 0.02, 0.05, 0.10]


def load_q1_q2():
    q1 = pd.read_csv(DATA_DIR / "cancellation_q1_2025.csv")
    q2 = pd.read_csv(DATA_DIR / "cancellation_q2_2025.csv")
    df = pd.concat([q1, q2], ignore_index=True)
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    df["month_num"] = df["FlightDate"].dt.month
    return df


def build_pipeline(numeric_features, model_type="lgbm", regularized=False):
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
    elif regularized:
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
    else:
        clf = LGBMClassifier(
            objective="binary",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def top_k_metrics(y_true, probs, fraction):
    k = max(1, int(np.ceil(len(y_true) * fraction)))
    idx = np.argsort(probs)[-k:]
    selected = y_true.iloc[idx]
    precision = float(selected.mean())
    recall = float(selected.sum() / max(1, y_true.sum()))
    return precision, recall


def evaluate_fold(config_name, fold_name, train_df, val_df, numeric_features, model_type, regularized):
    cols = numeric_features + CATEGORICAL
    X_train, y_train = train_df[cols], train_df[TARGET].astype(int)
    X_val, y_val = val_df[cols], val_df[TARGET].astype(int)

    pipe = build_pipeline(numeric_features, model_type=model_type, regularized=regularized)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_sec = time.time() - t0

    train_probs = pipe.predict_proba(X_train)[:, 1]
    val_probs = pipe.predict_proba(X_val)[:, 1]

    row = {
        "config": config_name,
        "fold": fold_name,
        "train_rows": len(X_train),
        "val_rows": len(X_val),
        "train_rate": float(y_train.mean()),
        "val_rate": float(y_val.mean()),
        "train_pr_auc": float(average_precision_score(y_train, train_probs)),
        "pr_auc": float(average_precision_score(y_val, val_probs)),
        "roc_auc": float(roc_auc_score(y_val, val_probs)),
        "brier_score": float(brier_score_loss(y_val, val_probs)),
        "log_loss": float(log_loss(y_val, val_probs)),
        "training_seconds": round(train_sec, 2),
    }

    for frac in CAPACITIES:
        pct = int(frac * 100)
        p, r = top_k_metrics(y_val, val_probs, frac)
        row[f"precision_at_{pct}pct"] = p
        row[f"recall_at_{pct}pct"] = r

    return row


def main():
    df = load_q1_q2()

    folds = [
        ("Jan-Feb -> Mar", df[df["month_num"] <= 2], df[df["month_num"] == 3]),
        ("Jan-Mar -> Apr", df[df["month_num"] <= 3], df[df["month_num"] == 4]),
        ("Jan-Apr -> May", df[df["month_num"] <= 4], df[df["month_num"] == 5]),
        ("Jan-May -> Jun", df[df["month_num"] <= 5], df[df["month_num"] == 6]),
        ("Q1 -> Q2", df[df["month_num"] <= 3], df[df["month_num"] >= 4]),
    ]

    configs = [
        ("A_lgbm_all", BASE_NUMERIC, "lgbm", False),
        ("B_lgbm_no_dom", [c for c in BASE_NUMERIC if c != "day_of_month"], "lgbm", False),
        ("C_lgbm_no_month", [c for c in BASE_NUMERIC if c != "month"], "lgbm", False),
        ("D_lgbm_no_dom_month", [c for c in BASE_NUMERIC if c not in ("day_of_month", "month")], "lgbm", False),
        ("E_lgbm_reg_no_dom_month", [c for c in BASE_NUMERIC if c not in ("day_of_month", "month")], "lgbm", True),
        ("F_logreg_no_dom_month", [c for c in BASE_NUMERIC if c not in ("day_of_month", "month")], "logreg", False),
    ]

    rows = []
    for cfg_name, feats, mtype, reg in configs:
        print(f"\nRunning {cfg_name} ({len(feats)} numeric features)...")
        for fold_name, tr, va in folds:
            res = evaluate_fold(cfg_name, fold_name, tr, va, feats, mtype, reg)
            rows.append(res)
            print(
                f"  {fold_name:14s} | train_PR={res['train_pr_auc']:.4f} | "
                f"val_PR={res['pr_auc']:.4f} | ROC={res['roc_auc']:.4f} | "
                f"P@5%={res['precision_at_5pct']:.4f} | P@10%={res['precision_at_10pct']:.4f}"
            )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(REPORT_DIR / "calendar_ablation_monthly_folds.csv", index=False)

    monthly_only = results_df[results_df["fold"] != "Q1 -> Q2"]
    summary = (
        monthly_only.groupby("config", sort=False)
        .agg(
            mean_pr_auc=("pr_auc", "mean"),
            median_pr_auc=("pr_auc", "median"),
            std_pr_auc=("pr_auc", "std"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_p_at_1pct=("precision_at_1pct", "mean"),
            mean_p_at_5pct=("precision_at_5pct", "mean"),
            mean_p_at_10pct=("precision_at_10pct", "mean"),
            mean_r_at_10pct=("recall_at_10pct", "mean"),
            mean_brier=("brier_score", "mean"),
            mean_log_loss=("log_loss", "mean"),
            mean_train_pr_auc=("train_pr_auc", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(REPORT_DIR / "calendar_ablation_summary.csv", index=False)

    print("\n=== EXPANDING MONTHLY CV SUMMARY (4 FOLDS: MAR, APR, MAY, JUN) ===")
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
