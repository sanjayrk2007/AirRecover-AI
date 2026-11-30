
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT
    / "reports/level_3/calibration/calibrated_q2_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports/level_3/calibration"

# Illustrative costs in INR per flight
FALSE_NEGATIVE_COST = 10_000
FALSE_POSITIVE_COST = 1_000


def main():
    df = pd.read_csv(INPUT_PATH)

    actual = df["DepDel15"].astype(int).to_numpy()
    probabilities = df["sigmoid_probability"].to_numpy()

    thresholds = np.arange(0.10, 0.501, 0.01)

    rows = []

    for threshold in thresholds:
        predicted = (probabilities >= threshold).astype(int)

        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())
        tp = int(((actual == 1) & (predicted == 1)).sum())

        total_cost = (
            fp * FALSE_POSITIVE_COST
            + fn * FALSE_NEGATIVE_COST
        )

        rows.append({
            "threshold": threshold,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "total_cost_inr": total_cost,
            "cost_per_flight": total_cost / len(df),
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT_DIR / "recovery_cost_analysis.csv",
        index=False,
    )

    best = results.loc[results["total_cost_inr"].idxmin()]

    print("\nRECOVERY COST ANALYSIS")
    print(results.round(2).to_string(index=False))

    print("\nLOWEST COST OPERATING POINT")
    print(best.to_string())

    print("\nCost assumptions:")
    print(f"False negative: ₹{FALSE_NEGATIVE_COST:,}")
    print(f"False positive: ₹{FALSE_POSITIVE_COST:,}")


if __name__ == "__main__":
    main()
