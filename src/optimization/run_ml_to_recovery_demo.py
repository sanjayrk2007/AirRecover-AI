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
FIXTURE_PATH = ROOT / "tests/fixtures/sample_flights.csv"


def main():
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)

    # Reuse the five checked-in synthetic fixture profiles cyclically
    # to create one ML input per synthetic recovery flight.
    # Repeated profiles are intentional: this is an integration smoke test,
    # not an independent prediction or model-performance evaluation.
    fixture = pd.read_csv(FIXTURE_PATH)
    if fixture.empty:
        raise ValueError(f"ML fixture is empty: {FIXTURE_PATH}")

    profile_ids = [
        str(fixture.iloc[i % len(fixture)]["flight_id"])
        for i in range(len(flights))
    ]
    model_inputs = pd.concat(
        [fixture.iloc[[i % len(fixture)]] for i in range(len(flights))],
        ignore_index=True,
    )
    model_inputs["flight_id"] = flights["flight_id"].astype(str).tolist()

    predictor = DisruptionPredictor()
    preds = predictor.predict_batch(model_inputs)

    if len(preds) != len(flights):
        raise RuntimeError(
            f"Expected {len(flights)} predictions, received {len(preds)}."
        )

    prediction_ids = [str(p["flight_id"]) for p in preds]
    expected_ids = flights["flight_id"].astype(str).tolist()
    if prediction_ids != expected_ids:
        raise RuntimeError("ML prediction IDs do not match recovery flight IDs in order.")

    ml_df = pd.DataFrame([
        {
            "flight_id": fid,
            "delay_probability": p["delay_probability"],
            "cancellation_probability": p["cancellation_probability"],
        }
        for fid, p in zip(expected_ids, preds)
    ])

    for column in ("delay_probability", "cancellation_probability"):
        values = ml_df[column]
        if not values.map(lambda value: pd.notna(value) and 0.0 <= value <= 1.0).all():
            raise ValueError(f"Invalid probability values in {column}.")

    if ml_df["flight_id"].duplicated().any():
        raise RuntimeError("Duplicate flight IDs in ML predictions.")

    ml_input_mapping = [
        {"flight_id": fid, "fixture_profile_id": profile_id}
        for fid, profile_id in zip(expected_ids, profile_ids)
    ]

    det_plan, det_sim = optimize_recovery_exact(flights, aircraft, lambda_cost=0.002)
    stoch_res = optimize_expected_under_ml_scenarios(flights, aircraft, ml_df, lambda_cost=0.002)

    out = {
        "note": "Synthetic integration smoke test: 16 recovery flights scored using five cyclically reused checked-in fixture profiles. Repeated profiles are not independent predictions and this is not a model-performance evaluation.",
        "ml_input_mapping": ml_input_mapping,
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
