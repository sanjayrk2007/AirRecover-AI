"""End-to-end ML -> OR demonstration with a report that clearly separates
four categories so a reader never has to guess which kind of statement
they're looking at:

  1. ml_predictions       -- what the ML layer output, verbatim, including
                             its own warnings (threshold source, low-
                             confidence labels) from src/ml/inference.py.
  2. scenario_assumptions -- how those predictions were turned into a
                             weighted scenario set: the quantile table used
                             (and whether it is a fitted artifact or the
                             documented fallback), the band-mass formulas,
                             and the cancellation-proxy parameters. See
                             src/optimization/scenario_framework.py.
  3. optimization_decisions -- the candidate plans considered, the plan
                             selected, and which scenario it was optimized
                             for.
  4. measured_outcomes    -- simulated delay/cost numbers from
                             deterministically re-running the selected plan
                             through simulate_network. These are
                             measurements of the SIMULATION, not predictions
                             or real operational results.

DATA PROVENANCE (read before citing any number from this script's output):
flights/aircraft are the small, fully synthetic Level 4 network from
`generate_synthetic_network.py`. ML predictions are produced by scoring a
checked-in, hand-built SYNTHETIC feature fixture
(tests/fixtures/sample_or_demo_flights.csv) through the real, trained
DisruptionPredictor -- but the FEATURES being scored are not real BTS/AA
flights. This script is a reproducibility-safe integration demonstration,
not a real-world performance or savings evaluation. For an evaluation on
real history, run this against features derived from
data/processed/ml/cancellation_v2/ once the full data pipeline has been
run locally (see README.md "Reproducibility") and swap `--fixture`.

Run with: python -m src.optimization.run_ml_to_recovery_demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.ml.inference import DisruptionPredictor
from src.optimization.optimize_recovery import (
    INPUT_DIR,
    OUTPUT_DIR,
    optimize_expected_under_ml_scenarios,
    optimize_recovery_exact,
    simulate_network,
)
from src.optimization.scenario_framework import build_network_scenarios, load_quantile_table

ROOT = Path(__file__).resolve().parents[2]

# Checked-in, hand-built synthetic fixture -- NOT real BTS data. Replaces
# the previous hardcoded path into data/processed/ml/cancellation_v2/,
# which is gitignored and does not exist on a fresh clone (confirmed:
# `python -m src.optimization.run_ml_to_recovery_demo` on a clean checkout
# previously failed with FileNotFoundError before this fix).
DEFAULT_FIXTURE_PATH = ROOT / "tests/fixtures/sample_or_demo_flights.csv"


def build_report(
    flights: pd.DataFrame, aircraft: pd.DataFrame, fixture_path: Path, lambda_cost: float = 0.002
) -> dict:
    sample = pd.read_csv(fixture_path)
    if len(sample) < len(flights):
        raise ValueError(
            f"Fixture {fixture_path} has {len(sample)} rows but the synthetic "
            f"network has {len(flights)} flights."
        )
    sample = sample.iloc[: len(flights)]

    predictor = DisruptionPredictor()
    raw_preds = predictor.predict_batch(sample)
    ml_predictions_by_flight = dict(zip(flights["flight_id"], raw_preds))
    ml_df = pd.DataFrame([
        {
            "flight_id": fid,
            "delay_probability": p["delay_probability"],
            "delay_severity_minutes": p["delay_severity_minutes"],
            "cancellation_probability": p["cancellation_probability"],
        }
        for fid, p in ml_predictions_by_flight.items()
    ])

    # ---- (1) ML PREDICTIONS -------------------------------------------------
    ml_predictions_section = {
        "note": (
            "Verbatim DisruptionPredictor output per flight, scored from a "
            "SYNTHETIC feature fixture (not real BTS data). delay_threshold_source "
            "and warnings below tell you whether the calibrated classifier was "
            "available in this environment."
        ),
        "predictions": [{"flight_id": fid, **pred} for fid, pred in ml_predictions_by_flight.items()],
    }

    # ---- (2) + (3): scenarios + optimization decisions ---------------------
    quantile_table = load_quantile_table()
    deterministic_plan, deterministic_sim = optimize_recovery_exact(flights, aircraft, lambda_cost=lambda_cost)
    ml_result = optimize_expected_under_ml_scenarios(flights, aircraft, ml_df, lambda_cost=lambda_cost)

    scenario_assumptions_section = {
        "quantile_table_is_fallback": quantile_table["is_fallback"],
        "quantile_table_fit_period": quantile_table.get("fit_period"),
        "quantile_table_source": quantile_table.get("source"),
        "scenarios": ml_result["scenarios"],
        "per_scenario_assumptions": ml_result["scenario_framework_assumptions"],
        "weights_sum_to_one": abs(sum(s["weight"] for s in ml_result["scenarios"]) - 1.0) <= 1e-5,
    }

    optimization_decisions_section = {
        "lambda_cost": lambda_cost,
        "deterministic_plan": deterministic_plan,
        "deterministic_plan_basis": (
            "optimize_recovery_exact on the nominal (no added disruption) scenario only -- "
            "what a recovery system WITHOUT the ML/scenario layer would decide."
        ),
        "ml_informed_plan": ml_result["selected_plan"],
        "ml_informed_plan_source": ml_result["selected_plan_source"],
        "ml_informed_plan_basis": (
            "optimize_expected_under_ml_scenarios: best candidate plan evaluated "
            "against the FULL weighted scenario set in scenario_assumptions.scenarios."
        ),
        "candidate_plans_evaluated": ml_result["candidate_plans_evaluated"],
        "plans_are_identical": deterministic_plan == ml_result["selected_plan"],
    }

    # ---- (4) MEASURED OUTCOMES ----------------------------------------------
    # Re-simulate both plans against the SAME scenario set so the comparison
    # is apples-to-apples (not "deterministic scored only on nominal").
    scenarios = build_network_scenarios(flights, ml_df)

    def _expected_outcome(plan: dict[str, str]) -> dict:
        exp_delay = 0.0
        cost = 0
        for s in scenarios:
            sim = simulate_network(s.flights, aircraft, plan)
            exp_delay += s.weight * float(sim["departure_delay_min"].sum())
            cost = int(sim["action_cost_inr"].sum())
        return {"expected_delay_min": round(exp_delay, 2), "cost_inr": cost}

    measured_outcomes_section = {
        "note": (
            "Simulated outcomes from re-running simulate_network (a deterministic "
            "rotation simulator, not a trained model) for each plan against the "
            "scenario set above. These are measurements of the synthetic "
            "simulation, not real operational results."
        ),
        "no_intervention": {
            "expected_delay_min": _expected_outcome({})["expected_delay_min"],
            "cost_inr": 0,
        },
        "deterministic_plan_under_full_scenario_set": _expected_outcome(deterministic_plan),
        "ml_informed_plan_under_full_scenario_set": {
            "expected_delay_min": ml_result["expected_propagated_delay_min"],
            "cost_inr": ml_result["total_cost_inr"],
        },
        "single_nominal_scenario_comparison_only": {
            "deterministic_departure_delay_min": int(deterministic_sim["departure_delay_min"].sum()),
            "deterministic_cost_inr": int(deterministic_sim["action_cost_inr"].sum()),
        },
    }

    return {
        "data_provenance": (
            "Synthetic Level 4 network (generate_synthetic_network.py) scored "
            "against a checked-in synthetic feature fixture "
            f"({fixture_path.relative_to(ROOT)}). NOT real BTS/AA data. "
            "Do not cite these numbers as a real-world performance or savings claim."
        ),
        "ml_predictions": ml_predictions_section,
        "scenario_assumptions": scenario_assumptions_section,
        "optimization_decisions": optimization_decisions_section,
        "measured_outcomes": measured_outcomes_section,
    }


def render_markdown(report: dict) -> str:
    lines = ["# ML-to-Recovery Demo Report", "", f"> {report['data_provenance']}", ""]

    lines += ["## 1. ML Predictions", ""]
    for p in report["ml_predictions"]["predictions"]:
        lines.append(
            f"- **{p['flight_id']}**: delay_probability={p['delay_probability']:.3f} "
            f"(threshold={p['delay_threshold']}, source={p['delay_threshold_source']}), "
            f"cancellation_probability={p['cancellation_probability']:.3f}, "
            f"risk_level={p['risk_level']}"
        )

    sa = report["scenario_assumptions"]
    lines += [
        "", "## 2. Scenario Assumptions", "",
        f"- Quantile table is fallback (not fit to real data): **{sa['quantile_table_is_fallback']}**",
        f"- Weights sum to 1.0: **{sa['weights_sum_to_one']}**", "",
        "| Scenario | Weight | Basis |", "|---|---:|---|",
    ]
    for s in sa["scenarios"]:
        lines.append(f"| {s['scenario']} | {s['weight']:.4f} | {s['basis']} |")

    od = report["optimization_decisions"]
    lines += [
        "", "## 3. Optimization Decisions", "",
        f"- Deterministic plan (nominal-only): `{od['deterministic_plan']}`",
        f"- ML-informed plan (full scenario set): `{od['ml_informed_plan']}` "
        f"(originally optimized for scenario: {od['ml_informed_plan_source']})",
        f"- Plans identical: **{od['plans_are_identical']}**",
    ]

    mo = report["measured_outcomes"]
    lines += [
        "", "## 4. Measured Outcomes (simulation only)", "",
        "| Plan | Expected delay (min) | Cost (INR) |", "|---|---:|---:|",
        f"| No intervention | {mo['no_intervention']['expected_delay_min']} | {mo['no_intervention']['cost_inr']} |",
        f"| Deterministic | {mo['deterministic_plan_under_full_scenario_set']['expected_delay_min']} | "
        f"{mo['deterministic_plan_under_full_scenario_set']['cost_inr']} |",
        f"| ML-informed | {mo['ml_informed_plan_under_full_scenario_set']['expected_delay_min']} | "
        f"{mo['ml_informed_plan_under_full_scenario_set']['cost_inr']} |",
        "", "_Numbers above are simulation measurements on a synthetic network, not real-world results._",
    ]

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="AirRecover AI ML-to-recovery demo")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument("--lambda-cost", type=float, default=0.002)
    args = parser.parse_args()

    aircraft = pd.read_csv(INPUT_DIR / "aircraft.csv")
    flights = pd.read_csv(INPUT_DIR / "flights.csv")
    flights["scheduled_departure_utc"] = pd.to_datetime(flights["scheduled_departure_utc"], utc=True)
    flights["scheduled_arrival_utc"] = pd.to_datetime(flights["scheduled_arrival_utc"], utc=True)

    report = build_report(flights, aircraft, args.fixture, lambda_cost=args.lambda_cost)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "ml_to_recovery_demo.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    md_path = OUTPUT_DIR / "ml_to_recovery_demo.md"
    with open(md_path, "w") as f:
        f.write(render_markdown(report))

    print("=== ML-TO-RECOVERY OPTIMIZATION DEMO ===")
    print(report["data_provenance"])
    print(f"\nSaved structured report: {json_path.relative_to(ROOT)}")
    print(f"Saved readable report:   {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
