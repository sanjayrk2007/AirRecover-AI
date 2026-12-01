"""Probabilistic disruption-scenario framework for the ML-to-OR pipeline.

WHY THIS MODULE EXISTS
-----------------------
The original `optimize_expected_under_ml_scenarios` (see git history of
`optimize_recovery.py`) built exactly three hardcoded scenarios with
illustrative, non-empirical constants: a 0.50/0.35/0.15 weight split, and
delay-magnitude multipliers (`* 0.5`, `* (0.5 + 2 * cancellation_probability)`)
applied directly to the delay-regression point estimate. That regression has
a Q3 retrospective R^2 of ~0.003 (see models/delay_regression/feature_schema.json)
-- i.e. no demonstrated predictive value -- so building scenario magnitudes on
top of it, scaled by arbitrary constants, produced numbers that looked
quantitative but were not actually derived from data.

This module replaces that construction with two ideas, each individually
defensible and testable:

1. Delay MAGNITUDE under a "flight is delayed" scenario comes from an
   empirical conditional quantile table (p50 / p75 / p90 of observed
   DepDelayMinutes, bucketed by the deployed classifier's predicted
   delay_probability -- see `src/ml/build_delay_severity_scenarios.py`,
   which also evaluates this against the point regression and a quantile
   regression alternative). This is data-fit, not an illustrative round
   number, and is reported with the data range and fit date it came from.

2. Scenario WEIGHTS are not fixed constants. Each flight's ML outputs are
   decomposed into three mutually exclusive, exhaustive outcome
   probabilities -- on_time / delayed / cancelled (see
   `decompose_outcome_probabilities`) -- which sum to 1 by construction.
   The "delayed" mass is then split into p50/p75/p90(+tail) quantile bands
   using the standard stochastic-programming technique of quantile-based
   scenario reduction: because p50/p75/p90 are quantiles of the SAME
   conditional distribution, the probability mass between them is fixed by
   definition (P(X<=q50)=0.50, P(q50<X<=q75)=0.25, P(q75<X<=q90)=0.15,
   P(X>q90)=0.10), so the weights are a mathematical consequence of the
   quantile choice, not a tunable knob picked for effect. Network-level
   scenario weights are the mean of these per-flight probabilities across
   the flights being optimized; `validate_scenario_weights` checks they sum
   to 1 (minus floating point tolerance).

   `cancellation_probability` therefore gets its OWN scenario branch with
   its own weight, rather than being folded in as a multiplier inside a
   delay-magnitude formula. It is never used as a deterministic trigger: a
   flight realizing the "cancellation_stress" scenario is one whose
   predicted cancellation_probability clears a configurable materiality
   threshold, and the scenario's WEIGHT (not a binary yes/no) is what the
   optimizer actually responds to.

LIMITATIONS (recorded here, not just in docs, so they travel with the code):

- Per-flight outcome probabilities are averaged to produce ONE network-wide
  weight per scenario. This assumes scenario realization is applied
  uniformly across the network conditional on each scenario "happening";
  it does not model that flight A's delay and flight B's delay might be
  correlated or anti-correlated. A full joint treatment would require
  either Monte Carlo sampling over per-flight outcome draws or an explicit
  dependency model -- out of scope here and recorded as a known limitation
  in docs/level_4_recovery_optimization_methodology.md.
- `cancellation_disruption_min` is a parametrized PROXY for the downstream
  operational/passenger disruption of a cancellation, expressed in the same
  delay-minutes units the existing optimizer understands (so the existing
  `simulate_rotation` / `optimize_recovery_exact` machinery did not need to
  change). It is NOT a measured figure; it is a configurable assumption
  that must be set per deployment context and is always reported alongside
  any result that used it.
- The empirical quantile table is fit on Q1+Q2 and only ever evaluated
  retrospectively on Q3, following the same chronological discipline as
  every other model artifact in this repository (see
  `build_calibrated_delay_classifier.py`). If no fitted table is present in
  a given environment, `load_quantile_table` returns an explicitly labeled
  FALLBACK table and every scenario built from it is flagged
  `quantile_table_is_fallback: True` so this is never silently mistaken for
  a validated figure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_QUANTILE_TABLE_PATH = (
    ROOT / "models/delay_severity_scenarios/quantile_table.json"
)

QUANTILE_LEVELS: tuple[str, ...] = ("p50", "p75", "p90")

# Probability mass each delay-quantile band represents, GIVEN that a flight
# is realized as "delayed" in a scenario. These are exact consequences of
# the quantile definitions, not free parameters:
#   P(X <= p50)        = 0.50
#   P(p50 < X <= p75)  = 0.25
#   P(p75 < X <= p90)  = 0.15
#   P(X > p90)         = 0.10  (modeled by the "tail" band)
DELAY_BAND_MASS: dict[str, float] = {
    "p50": 0.50,
    "p75": 0.25,
    "p90": 0.15,
    "tail": 0.10,
}
assert abs(sum(DELAY_BAND_MASS.values()) - 1.0) < 1e-9

# Beyond p90 the empirical table has very little data to estimate a higher
# quantile reliably, so the "tail" band's magnitude is an explicit,
# DOCUMENTED extrapolation (not a fresh empirical fit) of the p90 figure.
# This is a modeling assumption, flagged as such everywhere it is used.
TAIL_EXTRAPOLATION_MULTIPLIER = 1.5

DEFAULT_CANCELLATION_THRESHOLD = 0.05
DEFAULT_CANCELLATION_DISRUPTION_MIN = 180

FALLBACK_QUANTILE_TABLE: dict[str, Any] = {
    "bucket_edges": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "buckets": [
        {"bucket": 0, "p50": 10.0, "p75": 20.0, "p90": 35.0},
        {"bucket": 1, "p50": 14.0, "p75": 28.0, "p90": 48.0},
        {"bucket": 2, "p50": 18.0, "p75": 36.0, "p90": 60.0},
        {"bucket": 3, "p50": 24.0, "p75": 46.0, "p90": 75.0},
        {"bucket": 4, "p50": 32.0, "p75": 58.0, "p90": 95.0},
    ],
    "fit_period": None,
    "source": (
        "FALLBACK_DEFAULT -- NOT fit to data. These numbers are placeholder "
        "monotonic values only so the pipeline is runnable out of the box; "
        "run `python -m src.ml.build_delay_severity_scenarios` against the "
        "real Q1+Q2 processed datasets and commit "
        "models/delay_severity_scenarios/quantile_table.json to replace them "
        "before using any result for a real decision."
    ),
}


def load_quantile_table(path: Path | None = None) -> dict[str, Any]:
    """Load the fitted empirical delay-quantile table, or an explicitly
    labeled fallback if it has not been built in this environment."""
    path = path or DEFAULT_QUANTILE_TABLE_PATH
    if path.exists():
        with open(path) as f:
            table = json.load(f)
        table = dict(table)
        table["is_fallback"] = False
        return table
    table = json.loads(json.dumps(FALLBACK_QUANTILE_TABLE))  # deep copy
    table["is_fallback"] = True
    return table


def lookup_delay_quantiles(
    delay_probability: float, table: dict[str, Any]
) -> dict[str, float]:
    """Return {p50, p75, p90} delay-minutes for a single flight's predicted
    delay_probability, by bucket membership in the quantile table."""
    edges = table["bucket_edges"]
    buckets = table["buckets"]
    p = float(np.clip(delay_probability, 0.0, 1.0))
    # Rightmost edge is inclusive so probability == 1.0 lands in the last bucket.
    idx = int(np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(buckets) - 1))
    row = buckets[idx]
    return {level: float(row[level]) for level in QUANTILE_LEVELS}


def decompose_outcome_probabilities(
    delay_probability: float, cancellation_probability: float
) -> dict[str, float]:
    """Decompose one flight's ML outputs into mutually exclusive,
    exhaustive outcome probabilities: on_time / delayed / cancelled.

    Modeling assumption (documented, not hidden): delay_probability and
    cancellation_probability are treated as independent risk signals, with
    cancellation "first" -- i.e. P(cancelled) = cancellation_probability,
    and conditional on NOT being cancelled, P(delayed | not cancelled) =
    delay_probability. This is a simplification (the two underlying models
    were not trained as a single joint/multinomial model) but it guarantees
    the three outcomes sum to exactly 1, which a naive
    `delay_probability + cancellation_probability` split would not.
    """
    p_cancel = float(np.clip(cancellation_probability, 0.0, 0.95))
    p_delay_given_not_cancelled = float(np.clip(delay_probability, 0.0, 1.0))

    p_delayed = (1.0 - p_cancel) * p_delay_given_not_cancelled
    p_on_time = (1.0 - p_cancel) * (1.0 - p_delay_given_not_cancelled)

    total = p_on_time + p_delayed + p_cancel
    # Renormalize defensively against floating point drift only; should
    # already sum to 1 by construction.
    return {
        "p_on_time": p_on_time / total,
        "p_delayed": p_delayed / total,
        "p_cancelled": p_cancel / total,
    }


@dataclass
class ScenarioSpec:
    """One discrete network-wide disruption scenario."""

    name: str
    weight: float
    flights: pd.DataFrame
    assumptions: dict[str, Any] = field(default_factory=dict)


def validate_scenario_weights(scenarios: list[ScenarioSpec], tolerance: float = 1e-6) -> None:
    total = sum(s.weight for s in scenarios)
    if abs(total - 1.0) > tolerance:
        raise ValueError(
            f"Scenario weights must sum to 1.0, got {total:.8f} "
            f"across scenarios: {[s.name for s in scenarios]}"
        )


def validate_ml_predictions(flights: pd.DataFrame, ml_predictions: pd.DataFrame) -> pd.DataFrame:
    """Validate that ml_predictions covers flights 1-to-1 with valid [0, 1] probabilities."""
    required_columns = {"flight_id", "delay_probability", "cancellation_probability"}
    missing_columns = required_columns - set(ml_predictions.columns)
    if missing_columns:
        raise ValueError(f"ML predictions missing required columns: {sorted(missing_columns)}")
    if flights["flight_id"].isna().any():
        raise ValueError("Recovery flights contain null flight_id values.")
    if ml_predictions["flight_id"].isna().any():
        raise ValueError("ML predictions contain null flight_id values.")

    flight_ids = flights["flight_id"].astype(str)
    prediction_ids = ml_predictions["flight_id"].astype(str)
    if flight_ids.duplicated().any():
        raise ValueError("Recovery flights contain duplicate flight_id values.")
    if prediction_ids.duplicated().any():
        raise ValueError("ML predictions contain duplicate flight_id values.")

    missing_ids = set(flight_ids) - set(prediction_ids)
    unexpected_ids = set(prediction_ids) - set(flight_ids)
    if missing_ids or unexpected_ids:
        raise ValueError(
            "ML prediction coverage mismatch. "
            f"Missing: {sorted(missing_ids)}; unexpected: {sorted(unexpected_ids)}"
        )

    validated = ml_predictions.copy()
    validated["flight_id"] = prediction_ids
    for col in ("delay_probability", "cancellation_probability"):
        try:
            vals = pd.to_numeric(validated[col], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric values in {col}.") from exc
        if not np.isfinite(vals.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values found in {col}.")
        if not vals.between(0.0, 1.0).all():
            raise ValueError(f"{col} must contain probabilities in [0, 1].")
        validated[col] = vals
    return validated


def build_network_scenarios(
    flights: pd.DataFrame,
    ml_predictions: pd.DataFrame,
    quantile_table: dict[str, Any] | None = None,
    cancellation_threshold: float = DEFAULT_CANCELLATION_THRESHOLD,
    cancellation_disruption_min: int = DEFAULT_CANCELLATION_DISRUPTION_MIN,
) -> list[ScenarioSpec]:
    """Build the full set of probability-weighted network scenarios.

    `ml_predictions` must cover `flights` 1-to-1 with columns: flight_id,
    delay_probability, cancellation_probability (the delay_severity_minutes
    regression output is intentionally NOT a parameter here -- see module
    docstring).

    Returns 6 scenarios whose weights sum to 1.0:
      nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress
    """
    table = quantile_table if quantile_table is not None else load_quantile_table()
    validated = validate_ml_predictions(flights, ml_predictions)

    merged = flights.merge(
        validated[["flight_id", "delay_probability", "cancellation_probability"]],
        on="flight_id",
        how="inner",
        validate="one_to_one",
    )

    outcomes = merged.apply(
        lambda row: decompose_outcome_probabilities(
            row["delay_probability"], row["cancellation_probability"]
        ),
        axis=1,
        result_type="expand",
    )
    merged = pd.concat([merged, outcomes], axis=1)

    quantiles = merged["delay_probability"].apply(lambda p: lookup_delay_quantiles(p, table))
    for level in QUANTILE_LEVELS:
        merged[f"delay_quantile_{level}"] = quantiles.apply(lambda q: q[level])

    w_on_time = float(merged["p_on_time"].mean())
    w_delay = float(merged["p_delayed"].mean())
    w_cancel = float(merged["p_cancelled"].mean())

    w_delay_p50 = DELAY_BAND_MASS["p50"] * w_delay
    w_delay_p75 = DELAY_BAND_MASS["p75"] * w_delay
    w_delay_p90 = DELAY_BAND_MASS["p90"] * w_delay
    w_delay_tail = DELAY_BAND_MASS["tail"] * w_delay

    def _delay_scenario(level: str, weight: float, extrapolate: bool = False) -> ScenarioSpec:
        sc_flights = flights.copy()
        col = f"delay_quantile_{level}"
        quantile_values = merged[col] * (TAIL_EXTRAPOLATION_MULTIPLIER if extrapolate else 1.0)
        sc_flights["initial_delay_minutes"] = np.maximum(
            sc_flights["initial_delay_minutes"].to_numpy(),
            np.round(quantile_values.to_numpy()).astype(int),
        )
        name = "delay_tail" if extrapolate else f"delay_{level}"
        return ScenarioSpec(
            name=name,
            weight=weight,
            flights=sc_flights,
            assumptions={
                "basis": (
                    f"Empirical {level} quantile of DepDelayMinutes conditional on "
                    "predicted delay_probability bucket"
                    + (
                        f", extrapolated x{TAIL_EXTRAPOLATION_MULTIPLIER} beyond p90 "
                        "(sparse tail data -- documented assumption, not a fresh fit)"
                        if extrapolate
                        else ""
                    )
                ),
                "quantile_table_is_fallback": table.get("is_fallback", True),
                "quantile_table_fit_period": table.get("fit_period"),
                "band_probability_mass_given_delayed": (
                    DELAY_BAND_MASS["tail" if extrapolate else level]
                ),
            },
        )

    nominal = ScenarioSpec(
        name="nominal",
        weight=w_on_time,
        flights=flights.copy(),
        assumptions={
            "basis": "No additional disruption beyond already-known initial_delay_minutes.",
        },
    )
    delay_p50 = _delay_scenario("p50", w_delay_p50)
    delay_p75 = _delay_scenario("p75", w_delay_p75)
    delay_p90 = _delay_scenario("p90", w_delay_p90)
    delay_tail = _delay_scenario("p90", w_delay_tail, extrapolate=True)

    cancel_flights = flights.copy()
    cancel_mask = (merged["cancellation_probability"] >= cancellation_threshold).to_numpy()
    cancel_flights["initial_delay_minutes"] = np.where(
        cancel_mask,
        np.maximum(
            cancel_flights["initial_delay_minutes"].to_numpy(),
            cancellation_disruption_min,
        ),
        cancel_flights["initial_delay_minutes"].to_numpy(),
    )
    cancellation_stress = ScenarioSpec(
        name="cancellation_stress",
        weight=w_cancel,
        flights=cancel_flights,
        assumptions={
            "basis": (
                "Threshold-conditioned cancellation stress scenario (NOT a "
                "stochastic flight-level cancellation simulation): network weight "
                "equals mean predicted cancellation_probability, while flights with "
                f"predicted cancellation_probability >= {cancellation_threshold} "
                f"deterministically receive a {cancellation_disruption_min}-min "
                "disruption proxy in delay-minutes units so the existing rotation "
                "simulator can consume it unchanged."
            ),
            "flights_realizing_cancellation": (
                cancel_flights.loc[cancel_mask, "flight_id"].tolist()
            ),
            "cancellation_probability_used_as": (
                "scenario weight only -- never a deterministic trigger"
            ),
        },
    )

    scenarios = [nominal, delay_p50, delay_p75, delay_p90, delay_tail, cancellation_stress]
    validate_scenario_weights(scenarios)
    return scenarios


def scenario_summary_table(scenarios: list[ScenarioSpec]) -> pd.DataFrame:
    """Flatten scenario weights/assumptions into one reportable table."""
    rows = []
    for s in scenarios:
        rows.append(
            {
                "scenario": s.name,
                "weight": round(s.weight, 6),
                "flights_with_added_disruption": int(
                    (s.flights["initial_delay_minutes"].to_numpy()
                     != scenarios[0].flights["initial_delay_minutes"].to_numpy()).sum()
                ) if s.name != "nominal" else 0,
                "basis": s.assumptions.get("basis", ""),
            }
        )
    return pd.DataFrame(rows)
