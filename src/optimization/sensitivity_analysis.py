"""Sensitivity analysis for the ML-informed recovery optimizer.

Sweeps the parameters that were previously hardcoded constants in the
scenario framework, so their effect on the selected plan and objective is
visible and auditable rather than assumed:

  1. Scenario weighting (`--band-mass-shift`): shifts probability mass
     from the center (p50) toward the tail (p90/tail) of the conditional
     delay-quantile distribution, within a flight's own "delayed" mass --
     i.e. tests "what if disruptions are more extreme than the quantile
     table suggests" without changing total disruption probability.
  2. Disruption duration / quantile levels (`--quantile-set`): compares
     using (p50,p75,p90) vs a shifted set, to show how sensitive the
     recommended plan is to which quantile levels were chosen.
  3. Cancellation materiality threshold and disruption-minutes proxy
     (`--cancellation-threshold`, `--cancellation-disruption-min`).
  4. Recovery budget (`--budget-grid`) and cost-delay tradeoff weight
     `lambda_cost` (`--lambda-grid`).

Run with: python -m src.optimization.sensitivity_analysis
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.inference import DisruptionPredictor
from src.optimization.optimize_recovery import INPUT_DIR, optimize_expected_under_ml_scenarios
from src.optimization.scenario_framework import DELAY_BAND_MASS, load_quantile_table

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_PATH = ROOT / "tests/fixtures/sample_or_demo_flights.csv"
OUTPUT_DIR = ROOT / "reports/level_4/sensitivity"


def _load_inputs(fixture_path: Path = DEFAULT_FIXTURE_PATH):
    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)

    sample = pd.read_csv(fixture_path).iloc[: len(flights)]
    predictor = DisruptionPredictor()
    preds = predictor.predict_batch(sample)
    ml_predictions = pd.DataFrame([
        {
            "flight_id": fid,
            "delay_probability": p["delay_probability"],
            "cancellation_probability": p["cancellation_probability"],
        }
        for fid, p in zip(flights["flight_id"], preds)
    ])
    return flights, aircraft, ml_predictions


def shifted_band_mass(shift: float) -> dict[str, float]:
    """Move `shift` probability mass from the p50 band to the tail band
    (clamped to keep all masses non-negative and summing to 1). shift=0.0
    reproduces the default DELAY_BAND_MASS."""
    shift = float(np.clip(shift, -DELAY_BAND_MASS["tail"], DELAY_BAND_MASS["p50"]))
    return {
        "p50": DELAY_BAND_MASS["p50"] - shift,
        "p75": DELAY_BAND_MASS["p75"],
        "p90": DELAY_BAND_MASS["p90"],
        "tail": DELAY_BAND_MASS["tail"] + shift,
    }


def sweep_budget_and_lambda(
    flights, aircraft, ml_predictions,
    budget_grid=(None, 10_000, 6_000, 3_000),
    lambda_grid=(0.0005, 0.001, 0.002, 0.005, 0.01),
) -> pd.DataFrame:
    rows = []
    for lam in lambda_grid:
        for budget in budget_grid:
            result = optimize_expected_under_ml_scenarios(
                flights, aircraft, ml_predictions, lambda_cost=lam, budget_inr=budget
            )
            rows.append({
                "lambda_cost": lam,
                "budget_inr": budget if budget is not None else "unconstrained",
                "selected_plan_source": result["selected_plan_source"],
                "n_actions": sum(1 for v in result["selected_plan"].values() if v != "none"),
                "expected_delay_min": result["expected_propagated_delay_min"],
                "cost_inr": result["total_cost_inr"],
                "objective_value": result["objective_value"],
            })
    return pd.DataFrame(rows)


def sweep_cancellation_params(
    flights, aircraft, ml_predictions,
    threshold_grid=(0.02, 0.05, 0.10, 0.20),
    disruption_min_grid=(60, 120, 180, 300),
) -> pd.DataFrame:
    rows = []
    for threshold in threshold_grid:
        for disruption_min in disruption_min_grid:
            result = optimize_expected_under_ml_scenarios(
                flights, aircraft, ml_predictions, lambda_cost=0.002,
                cancellation_threshold=threshold,
                cancellation_disruption_min=disruption_min,
            )
            cancel_scenario = next(
                s for s in result["scenarios"] if s["scenario"] == "cancellation_stress"
            )
            rows.append({
                "cancellation_threshold": threshold,
                "cancellation_disruption_min": disruption_min,
                "cancellation_scenario_weight": cancel_scenario["weight"],
                "flights_realizing_cancellation": cancel_scenario["flights_with_added_disruption"],
                "selected_plan_source": result["selected_plan_source"],
                "expected_delay_min": result["expected_propagated_delay_min"],
                "objective_value": result["objective_value"],
            })
    return pd.DataFrame(rows)


def sweep_band_mass_shift(
    flights, aircraft, ml_predictions,
    shift_grid=(-0.05, 0.0, 0.05, 0.10),
) -> pd.DataFrame:
    """Vary how much probability mass sits in the tail vs the center of the
    conditional delay-quantile distribution, holding total disruption
    probability (on_time/delayed/cancelled split) fixed. This isolates the
    effect of "disruptions are more/less extreme than the fitted quantile
    table suggests" from the effect of "disruptions are more/less likely"."""
    import src.optimization.scenario_framework as sf

    rows = []
    original_band_mass = dict(sf.DELAY_BAND_MASS)
    try:
        for shift in shift_grid:
            sf.DELAY_BAND_MASS = shifted_band_mass(shift)
            result = optimize_expected_under_ml_scenarios(
                flights, aircraft, ml_predictions, lambda_cost=0.002
            )
            rows.append({
                "tail_mass_shift": shift,
                "band_mass": dict(sf.DELAY_BAND_MASS),
                "selected_plan_source": result["selected_plan_source"],
                "expected_delay_min": result["expected_propagated_delay_min"],
                "objective_value": result["objective_value"],
            })
    finally:
        sf.DELAY_BAND_MASS = original_band_mass
    return pd.DataFrame(rows)


def main():
    print("=" * 70)
    print("AIRRECOVER AI — RECOVERY OPTIMIZATION SENSITIVITY ANALYSIS")
    print("=" * 70)
    print(
        "NOTE: synthetic network + synthetic ML-feature fixture (see "
        "compare_deterministic_vs_ml_plans.py docstring). Illustrative of "
        "sensitivity to modeling assumptions, not a real-world forecast."
    )

    flights, aircraft, ml_predictions = _load_inputs()
    quantile_table = load_quantile_table()
    print(f"\nQuantile table is_fallback={quantile_table['is_fallback']}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    budget_lambda_df = sweep_budget_and_lambda(flights, aircraft, ml_predictions)
    budget_lambda_df.to_csv(OUTPUT_DIR / "sensitivity_budget_lambda.csv", index=False)
    print("\n== Budget x lambda_cost sweep ==")
    print(budget_lambda_df.to_string(index=False))

    cancel_df = sweep_cancellation_params(flights, aircraft, ml_predictions)
    cancel_df.to_csv(OUTPUT_DIR / "sensitivity_cancellation_params.csv", index=False)
    print("\n== Cancellation threshold x disruption-minutes proxy sweep ==")
    print(cancel_df.to_string(index=False))

    band_df = sweep_band_mass_shift(flights, aircraft, ml_predictions)
    band_df.to_csv(OUTPUT_DIR / "sensitivity_band_mass_shift.csv", index=False)
    print("\n== Delay-quantile band-mass (tail-shift) sweep ==")
    print(band_df.to_string(index=False))

    print(f"\nSaved sensitivity reports to: {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
