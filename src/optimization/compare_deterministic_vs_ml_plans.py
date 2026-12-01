"""Compare deterministic and ML-informed recovery plans under IDENTICAL
scenarios, budgets, and objective function.

"Deterministic" here means: a plan computed by `optimize_recovery_exact`
against only the known/observed `initial_delay_minutes` (the "nominal"
scenario, i.e. as if no further disruption will occur) -- this is what a
recovery system without any predictive layer would do.

"ML-informed" means: a plan selected by `optimize_expected_under_ml_scenarios`,
which considers the full probabilistic scenario set built from ML outputs.

The two plans are then BOTH evaluated under the exact same scenario set,
the same budget, and the same objective function
(`expected_delay_min + lambda_cost * cost_inr`) -- so any difference in the
reported numbers reflects the planning approach, not a difference in how
they were scored. This directly answers "does using the ML layer change
the recovery decision, and is that decision better under uncertainty?"
without claiming anything about real-world dollar savings (the cost figures
remain the same illustrative INR placeholders already used elsewhere in
this repository).

Run with: python -m src.optimization.compare_deterministic_vs_ml_plans
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.inference import DisruptionPredictor
from src.optimization.optimize_recovery import (
    INPUT_DIR,
    MANUAL_RECOVERY_PLAN,
    optimize_expected_under_ml_scenarios,
    optimize_recovery_exact,
    simulate_network,
)
from src.optimization.scenario_framework import build_network_scenarios

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_PATH = ROOT / "tests/fixtures/sample_or_demo_flights.csv"
OUTPUT_DIR = ROOT / "reports/level_4/recovery"


def _load_ml_predictions(flights: pd.DataFrame, fixture_path: Path) -> pd.DataFrame:
    """Score the synthetic network's flights against a checked-in,
    synthetic (non-BTS) feature fixture. See tests/fixtures/sample_or_demo_flights.csv
    for provenance -- this is NOT real BTS data and must not be read as a
    real-world evaluation of American Airlines operations."""
    sample = pd.read_csv(fixture_path)
    if len(sample) < len(flights):
        raise ValueError(
            f"Fixture {fixture_path} has {len(sample)} rows but the synthetic "
            f"network has {len(flights)} flights; extend the fixture before running this script."
        )
    predictor = DisruptionPredictor()
    preds = predictor.predict_batch(sample.iloc[: len(flights)])
    return pd.DataFrame([
        {
            "flight_id": fid,
            "delay_probability": p["delay_probability"],
            "delay_severity_minutes": p["delay_severity_minutes"],
            "cancellation_probability": p["cancellation_probability"],
            "delay_threshold_source": p["delay_threshold_source"],
        }
        for fid, p in zip(flights["flight_id"], preds)
    ])


def evaluate_plan_under_scenarios(
    plan_name: str,
    plan: dict[str, str],
    scenarios,
    aircraft: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate ONE fixed plan under the FULL scenario set -- the same
    evaluation every candidate goes through inside
    optimize_expected_under_ml_scenarios, exposed standalone here so
    deterministic and ML-informed plans can be scored identically."""
    exp_delay = 0.0
    cost = 0
    per_scenario = []
    for scenario in scenarios:
        sim = simulate_network(scenario.flights, aircraft, plan)
        scenario_delay = float(sim["departure_delay_min"].sum())
        scenario_cost = int(sim["action_cost_inr"].sum())
        exp_delay += scenario.weight * scenario_delay
        cost = scenario_cost
        per_scenario.append({
            "scenario": scenario.name, "weight": scenario.weight, "simulated_delay_min": scenario_delay,
        })
    return {
        "plan_name": plan_name,
        "expected_delay_min": round(exp_delay, 2),
        "cost_inr": cost,
        "n_actions": sum(1 for v in plan.values() if v != "none"),
        "per_scenario": per_scenario,
    }


def run_comparison(
    flights: pd.DataFrame,
    aircraft: pd.DataFrame,
    ml_predictions: pd.DataFrame,
    lambda_cost: float = 0.002,
    budget_grid: tuple[int | None, ...] = (None, 10_000, 6_000, 3_000),
) -> pd.DataFrame:
    """Compare deterministic vs ML-informed plans across a budget grid,
    under the identical scenario set and objective for each budget."""
    rows = []
    for budget_inr in budget_grid:
        scenarios = build_network_scenarios(flights, ml_predictions)

        deterministic_plan, _ = optimize_recovery_exact(
            scenarios[0].flights, aircraft, lambda_cost=lambda_cost, budget_inr=budget_inr
        )
        ml_result = optimize_expected_under_ml_scenarios(
            flights, aircraft, ml_predictions, lambda_cost=lambda_cost, budget_inr=budget_inr
        )

        plans = {
            "no_intervention": {},
            "manual_plan": MANUAL_RECOVERY_PLAN,
            "deterministic_nominal_only": deterministic_plan,
            "ml_informed": ml_result["selected_plan"],
        }

        for plan_name, plan in plans.items():
            try:
                result = evaluate_plan_under_scenarios(plan_name, plan, scenarios, aircraft)
            except ValueError as exc:
                rows.append({
                    "budget_inr": budget_inr, "plan_name": plan_name,
                    "expected_delay_min": None, "cost_inr": None, "n_actions": None,
                    "objective_value": None, "infeasible_reason": str(exc),
                })
                continue
            if budget_inr is not None and result["cost_inr"] > budget_inr:
                result["infeasible_reason"] = (
                    f"cost {result['cost_inr']} exceeds budget {budget_inr}"
                )
                result["objective_value"] = None
            else:
                result["objective_value"] = round(
                    result["expected_delay_min"] + lambda_cost * result["cost_inr"], 2
                )
                result["infeasible_reason"] = None
            result["budget_inr"] = budget_inr
            rows.append({k: v for k, v in result.items() if k != "per_scenario"})

    return pd.DataFrame(rows)


def main():
    print("=" * 70)
    print("AIRRECOVER AI — DETERMINISTIC vs ML-INFORMED RECOVERY PLAN COMPARISON")
    print("=" * 70)
    print(
        "NOTE: flights/aircraft are the small, fully synthetic Level 4 network "
        "(src/optimization/generate_synthetic_network.py); ml_predictions are "
        "scored from a checked-in SYNTHETIC feature fixture "
        "(tests/fixtures/sample_or_demo_flights.csv), not real BTS/AA data. "
        "Numbers below are illustrative of the METHOD, not a real-world "
        "performance or savings claim."
    )

    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)

    ml_predictions = _load_ml_predictions(flights, DEFAULT_FIXTURE_PATH)

    comparison = run_comparison(flights, aircraft, ml_predictions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "deterministic_vs_ml_comparison.csv"
    comparison.to_csv(out_path, index=False)

    print("\n" + comparison.to_string(index=False))
    print(f"\nSaved: {out_path.relative_to(ROOT)}")

    summary_path = OUTPUT_DIR / "deterministic_vs_ml_comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "note": (
                    "Illustrative method comparison on a synthetic network and "
                    "synthetic ML-feature fixture. Not a real-world performance claim."
                ),
                "rows": comparison.where(comparison.notna(), None).to_dict(orient="records"),
            },
            f, indent=2, default=str,
        )
    print(f"Saved: {summary_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
