
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT
    / "reports/level_3/calibration/calibrated_q2_predictions.csv"
)

OUTPUT_DIR = ROOT / "reports/level_3/calibration"

FALSE_NEGATIVE_COST = 10_000
FALSE_POSITIVE_COST = 1_000

CAPACITIES = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]


def main():
    df = pd.read_csv(INPUT_PATH)

    df = df.sort_values(
        "sigmoid_probability",
        ascending=False,
    ).reset_index(drop=True)

    actual = df["DepDel15"].astype(int).to_numpy()
    n = len(df)

    rows = []

    # No intervention baseline: every actual delay incurs FN cost.
    baseline_cost = int(actual.sum()) * FALSE_NEGATIVE_COST

    for capacity in CAPACITIES:
        budget = int(n * capacity)

        predicted = np.zeros(n, dtype=int)
        predicted[:budget] = 1

        tp = int(((actual == 1) & (predicted == 1)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())

        total_cost = (
            fp * FALSE_POSITIVE_COST
            + fn * FALSE_NEGATIVE_COST
        )

        rows.append({
            "capacity": capacity,
            "interventions": budget,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision_at_capacity": tp / budget if budget else 0,
            "delay_capture_rate": tp / actual.sum(),
            "total_cost_inr": total_cost,
            "cost_per_flight": total_cost / n,
            "savings_vs_no_intervention": baseline_cost - total_cost,
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT_DIR / "recovery_capacity_analysis.csv",
        index=False,
    )

    print("\nCAPACITY-CONSTRAINED RECOVERY ANALYSIS")
    print(results.round(4).to_string(index=False))

    print("\nNO-INTERVENTION BASELINE")
    print(f"Total cost: ₹{baseline_cost:,.0f}")

    print("\nBest tested capacity:")
    print(
        results.loc[
            results["total_cost_inr"].idxmin()
        ].to_string()
    )


if __name__ == "__main__":
    main()
