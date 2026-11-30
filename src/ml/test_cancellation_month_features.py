from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/ml/modeling"
REPORT_DIR = ROOT / "reports/level_3/cancellation_model_comparison"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Cancelled"
CATEGORICAL = ["Origin", "Dest"]

NUMERIC = [
    "day_of_week", "day_of_month", "is_weekend",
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


def load_quarter(quarter):
    return pd.read_csv(
        DATA_DIR / f"cancellation_{quarter}_2025.csv"
    )


def prepare_features(df, configuration):
    X = df[NUMERIC + CATEGORICAL + ["month"]].copy()

    if configuration == "no_month":
        X = X.drop(columns=["month"])

    elif configuration == "cyclical_month":
        month = X["month"].astype(float)

        X["month_sin"] = np.sin(2 * np.pi * month / 12)
        X["month_cos"] = np.cos(2 * np.pi * month / 12)

        X = X.drop(columns=["month"])

    return X


def build_pipeline(configuration):
    numeric_features = NUMERIC.copy()

    if configuration == "original":
        numeric_features.append("month")
    elif configuration == "cyclical_month":
        numeric_features.extend(["month_sin", "month_cos"])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features,
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                )),
            ]),
            CATEGORICAL,
        ),
    ])

    classifier = LGBMClassifier(
        objective="binary",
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
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def evaluate(X_train, y_train, X_val, y_val, config, split):
    model = build_pipeline(config)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    return {
        "configuration": config,
        "validation_period": split,
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "pr_auc": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities),
    }


def main():
    q1 = load_quarter("q1")
    q2 = load_quarter("q2")

    q1["FlightDate"] = pd.to_datetime(q1["FlightDate"])

    # Internal chronological split:
    # January-February training, March validation.
    internal_train = q1[q1["FlightDate"].dt.month < 3]
    internal_val = q1[q1["FlightDate"].dt.month == 3]

    results = []

    for config in ["original", "no_month", "cyclical_month"]:
        print(f"\nTesting: {config}")

        # Internal Q1 validation
        X_train = prepare_features(internal_train, config)
        y_train = internal_train[TARGET].astype(int)

        X_val = prepare_features(internal_val, config)
        y_val = internal_val[TARGET].astype(int)

        result = evaluate(
            X_train, y_train, X_val, y_val,
            config, "Jan-Feb -> March",
        )
        results.append(result)

        print(
            f"Internal PR-AUC: {result['pr_auc']:.5f} | "
            f"ROC-AUC: {result['roc_auc']:.5f}"
        )

        # External Q1 -> Q2 validation
        X_train = prepare_features(q1, config)
        y_train = q1[TARGET].astype(int)

        X_val = prepare_features(q2, config)
        y_val = q2[TARGET].astype(int)

        result = evaluate(
            X_train, y_train, X_val, y_val,
            config, "Q1 -> Q2",
        )
        results.append(result)

        print(
            f"Q2 PR-AUC: {result['pr_auc']:.5f} | "
            f"ROC-AUC: {result['roc_auc']:.5f}"
        )

    results_df = pd.DataFrame(results)

    output = REPORT_DIR / "month_feature_ablation.csv"
    results_df.to_csv(output, index=False)

    print("\nFINAL COMPARISON")
    print(results_df.to_string(index=False))
    print(f"\nSaved: {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
