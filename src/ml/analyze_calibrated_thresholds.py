# NOTE (ML completion patch): this threshold search runs against
# calibrate_delay_classifier.py's disconnected experiment artifact
# (see the note at the top of that file) and its result was never
# attached to a deployed model or to inference.py. For the threshold
# actually used in production, see
# models/delay_classification/calibrated_feature_schema.json, produced
# by build_calibrated_delay_classifier.py. Kept for historical
# comparison only.
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "reports/level_3/calibration/calibrated_q2_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports/level_3/calibration"


def main():
    df = pd.read_csv(DATA_PATH)

    y_true = df["DepDel15"].astype(int).to_numpy()
    probabilities = df["sigmoid_probability"].to_numpy()

    thresholds = np.arange(0.10, 0.71, 0.025)

    rows = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        rows.append({
            "threshold": threshold,
            "precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_true, predictions, zero_division=0
            ),
            "predicted_delays": int(predictions.sum()),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_negatives": int(tn),
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT_DIR / "sigmoid_threshold_analysis.csv",
        index=False,
    )

    print("\nSIGMOID CALIBRATED THRESHOLD ANALYSIS")
    print(results.round(4).to_string(index=False))

    print("\nBEST F1 THRESHOLD")
    print(
        results.loc[
            results["f1"].idxmax()
        ].to_string()
    )


if __name__ == "__main__":
    main()
