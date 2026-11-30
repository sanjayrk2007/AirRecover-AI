import json
from pathlib import Path
import pandas as pd
from src.ml.inference import DisruptionPredictor
from src.optimization.optimize_recovery import (
    INPUT_DIR,
    OUTPUT_DIR,
    optimize_expected_under_ml_scenarios,
    optimize_recovery_exact,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_BTS_PATH = ROOT / "data/processed/ml/cancellation_v2/cancellation_q3_v2.csv"


def main():
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)

    # Sample 16 representative Q3 BTS records as synthetic scenario inputs.
    # NOTE: This is an illustrative ML-to-OR integration demonstration; synthetic
    # network legs do not represent real-time AA rotations.
    bts_sample = pd.read_csv(SAMPLE_BTS_PATH, nrows=16)
    predictor = DisruptionPredictor()
    preds = predictor.predict_batch(bts_sample)

    ml_df = pd.DataFrame([
        {
            "flight_id": fid,
            "delay_probability": p["delay_probability"],
            "delay_severity_minutes": p["delay_severity_minutes"],
            "cancellation_probability": p["cancellation_probability"],
        }
        for fid, p in zip(flights["flight_id"], preds)
    ])

    det_plan, det_sim = optimize_recovery_exact(flights, aircraft, lambda_cost=0.002)
    stoch_res = optimize_expected_under_ml_scenarios(flights, aircraft, ml_df, lambda_cost=0.002)

    out = {
        "note": "Synthetic scenario demonstration: ML predictions from 16 BTS Q3 records mapped to synthetic legs.",
        "deterministic_plan": det_plan,
        "deterministic_delay_min": int(det_sim["departure_delay_min"].sum()),
        "deterministic_cost_inr": int(det_sim["action_cost_inr"].sum()),
        "ml_weighted_result": stoch_res,
    }
    with open(OUTPUT_DIR / "ml_to_recovery_demo.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== ML-TO-RECOVERY OPTIMIZATION DEMO ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
