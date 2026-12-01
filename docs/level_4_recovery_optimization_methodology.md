# Level 4 — Recovery Optimization Methodology

This document describes the ML-to-OR recovery pipeline as it exists after
the probabilistic-scenario revision (see `reports/level_4/` for generated
outputs referenced throughout). It supersedes the informal description in
the README's "Architecture" section for anything concerning scenario
construction, and should be read alongside
`docs/level_3_ml_documentation.md` (ML layer) for the full pipeline.

## 1. What changed, and why

The original `optimize_expected_under_ml_scenarios` built exactly three
scenarios with illustrative constants: fixed weights (0.50 / 0.35 / 0.15)
and delay-magnitude multipliers (`x0.5`, `x(0.5 + 2*cancellation_probability)`)
applied directly to the delay-minutes **point regression**, which has a Q3
retrospective R^2 of approximately 0.003 — i.e., no demonstrated predictive
value over predicting the mean (`models/delay_regression/feature_schema.json`).
Scenario magnitudes built on that regression, scaled by arbitrary round
numbers, looked quantitative without being data-derived.

The revised pipeline (`src/optimization/scenario_framework.py`) replaces
this with:

1. **Data-derived delay magnitudes.** An empirical conditional quantile
   table — p50/p75/p90 of observed `DepDelayMinutes`, bucketed by the
   deployed classifier's predicted `delay_probability` — built and
   evaluated by `src/ml/build_delay_severity_scenarios.py` against two
   alternatives (the existing point regression reused as a degenerate
   quantile estimate, and a gradient-boosted quantile regression), using
   pinball loss and empirical coverage on a true Q1+Q2 holdout (never Q3).
2. **Probability-consistent scenario weights.** Each flight's
   `delay_probability` and `cancellation_probability` are decomposed into
   three mutually exclusive, exhaustive outcomes — on-time / delayed /
   cancelled — that sum to 1 by construction
   (`decompose_outcome_probabilities`). The "delayed" mass is split across
   p50/p75/p90(+tail) quantile bands using **quantile-based scenario
   reduction**, a standard discrete-approximation technique in stochastic
   programming: because p50/p75/p90 are quantiles of the same conditional
   distribution, the probability mass between them (50% / 25% / 15% / 10%
   tail) is a mathematical consequence of the quantile choice, not a free
   parameter. Network-level scenario weights are the mean of these
   per-flight probabilities; `validate_scenario_weights` asserts they sum
   to 1 at runtime (also covered by a unit test).
3. **Cancellation as a threshold-conditioned stress scenario.**
   `cancellation_probability` is never multiplied into a delay-magnitude
   formula. It gets a dedicated `cancellation_stress` scenario whose
   *weight* is the mean predicted cancellation probability across flights,
   and whose *magnitude* is a configurable `cancellation_disruption_min`
   proxy applied deterministically to flights whose predicted cancellation
   probability clears a configurable materiality threshold (default 0.05).
   This is a simplifying, threshold-conditioned scenario assumption — **not**
   a stochastic flight-level cancellation simulation and never a
   deterministic per-flight cancellation trigger.

The delay-minutes point regression remains deployed and is still reported
by `inference.py` for visibility, exactly as before; this layer simply
stops using it to size scenario magnitudes.

## 2. Scenario set

Six scenarios are built per optimization call, with weights that sum to
exactly 1.0 (enforced by `validate_scenario_weights`):

| Scenario | Weight basis | Magnitude basis |
|---|---|---|
| `nominal` | mean P(on time) across flights | No added disruption |
| `delay_p50` | mean P(delayed) x 0.50 | Empirical p50 delay-minutes quantile |
| `delay_p75` | mean P(delayed) x 0.25 | Empirical p75 quantile |
| `delay_p90` | mean P(delayed) x 0.15 | Empirical p90 quantile |
| `delay_tail` | mean P(delayed) x 0.10 | p90 quantile x 1.5 (documented extrapolation) |
| `cancellation_stress` | mean P(cancelled) | `cancellation_disruption_min` proxy on flights above threshold |

## 3. Optimization procedure

For each scenario, `optimize_recovery_exact` generates a candidate recovery
plan optimized for that scenario alone. Every candidate (plus the existing
`MANUAL_RECOVERY_PLAN` baseline and a no-intervention plan) is then
evaluated under the **full weighted scenario set**, and the candidate with
the lowest `expected_delay + lambda_cost * cost` is selected. This is a
standard two-stage (generate-then-evaluate) heuristic for scenario-based
recovery optimization: it is tractable and auditable for this network size,
but is not guaranteed to find the joint optimum across all six scenarios
simultaneously — a full stochastic-programming formulation (e.g. explicit
recourse variables) is future work, noted in Limitations below.

**Known behavior, not a bug:** a candidate plan is only usable if it stays
feasible under every scenario it is evaluated against. In particular,
`simulate_rotation` rejects `initial_disruption_response` on a flight with
zero `initial_delay_minutes`. Because the `nominal` scenario never adds
delay to flights that start at zero, a plan that assigns
`initial_disruption_response` to a flight only disrupted in a
higher-quantile scenario will be infeasible under `nominal` and is
correctly excluded from the candidate set. This is a consequence of the
existing single-stage ("here-and-now") decision framework: plans are
committed before the uncertain scenario is realized, so an action that only
makes sense in one specific realization is not robust and should not be
selected blindly. A two-stage recourse model (commit now, adjust once the
scenario is observed) would relax this, at the cost of materially more
modeling complexity — see Limitations.

## 4. Deterministic vs. ML-informed comparison

`src/optimization/compare_deterministic_vs_ml_plans.py` computes:
- **Deterministic plan**: `optimize_recovery_exact` on the `nominal`
  scenario only — i.e. what a system without any predictive/scenario layer
  would decide.
- **ML-informed plan**: the selected candidate from
  `optimize_expected_under_ml_scenarios`.

Both are then evaluated under the **identical** scenario set, budget, and
objective function via `evaluate_plan_under_scenarios`, so any reported
difference reflects the planning approach rather than a scoring mismatch.

**Honest finding from the current synthetic network:** in the default
(no-budget-pressure) case, the two plans frequently coincide on this
16-flight toy network, because the feasibility rule above narrows the
candidate set sharply and only a few flights have a nonzero baseline delay
to act on. The comparison script is built to surface and report a
difference when one exists (and does show different selections at tighter
budgets), not to manufacture one. Treat the magnitude of any reported gap
as illustrative of the METHOD on this toy network, not a forecast of
real-world savings.

## 5. Sensitivity analysis

`src/optimization/sensitivity_analysis.py` sweeps:
- **Budget x lambda_cost** (`sweep_budget_and_lambda`): how the selected
  plan's action count, expected delay, and cost shift across a
  budget/cost-weight grid.
- **Cancellation threshold x disruption-minutes proxy**
  (`sweep_cancellation_params`): how many flights are realized as
  "cancelled" and the resulting expected delay, as both parameters vary.
- **Delay-quantile band mass** (`sweep_band_mass_shift`): shifts
  probability mass from the p50 band toward the tail band (holding total
  disruption probability fixed) to show sensitivity to "disruptions are
  more extreme than the fitted quantile table suggests."

All three are regression-tested for the expected monotonic direction (e.g.
tighter budgets never increase cost; more tail mass never decreases
expected delay) in `tests/test_recovery_pipeline_v2.py`.

## 6. Reporting structure

`run_ml_to_recovery_demo.py` produces a report with four clearly separated
sections, so a reader never has to guess which kind of statement they are
looking at:

1. `ml_predictions` — verbatim `DisruptionPredictor` output, including its
   own threshold-source and low-confidence warnings.
2. `scenario_assumptions` — how predictions became scenario weights/
   magnitudes, including whether the quantile table is a fitted artifact or
   the labeled fallback.
3. `optimization_decisions` — the deterministic plan, the ML-informed plan,
   which scenario it was originally optimized for, and every candidate
   plan's objective value.
4. `measured_outcomes` — simulation results (via `simulate_network`, a
   deterministic function, not a model) for each plan under the full
   scenario set.

Both a machine-readable JSON (`reports/level_4/recovery/ml_to_recovery_demo.json`)
and a human-readable Markdown (`reports/level_4/recovery/ml_to_recovery_demo.md`)
are produced.

## 7. Data provenance (read before citing any number)

The synthetic operational network
(`data/synthetic/operations/{aircraft,flights}.csv`, 4 aircraft / 16
flights / single day) is fully synthetic, generated by
`generate_synthetic_network.py`, and is explicitly distinguished from real
BTS/AA history per the top-level README. The ML predictions consumed by
the scripts above are produced by scoring a checked-in, hand-built
synthetic feature fixture (`tests/fixtures/sample_or_demo_flights.csv`)
through the real, trained `DisruptionPredictor` — but the *features* being
scored are synthetic, not drawn from real flights. **No script in this
repository currently evaluates the OR layer against real BTS-derived
predictions end to end**, because doing so requires the full historical
data pipeline to have been run locally (raw BTS archives and all
`data/processed/` outputs are gitignored — see README "Reproducibility").
Every number produced by the scripts in this document is illustrative of
the *method*, not a real-world performance, delay-reduction, or cost-saving
claim.

## 8. Limitations carried forward

1. Per-flight outcome probabilities are averaged into one network-wide
   weight per scenario; this assumes scenario realization is applied
   uniformly across the network and does not model correlation between
   individual flights' disruptions. A full joint treatment would need
   either Monte Carlo sampling over per-flight outcome draws or an explicit
   dependency model.
2. `cancellation_disruption_min` is a configurable PROXY for downstream
   cancellation disruption, expressed in delay-minutes units so the
   existing rotation simulator could consume it without an architecture
   change. It is not a measured cost and must be set deliberately per
   deployment context.
3. The empirical quantile table ships with an explicitly labeled
   `FALLBACK_DEFAULT` (see `scenario_framework.FALLBACK_QUANTILE_TABLE`)
   until `build_delay_severity_scenarios.py` is run against real Q1+Q2
   data in a given environment. Every scenario built from the fallback is
   flagged `quantile_table_is_fallback: true` in its assumptions.
4. The two-stage "generate candidates per scenario, then evaluate against
   all scenarios" procedure is a heuristic, not an exact stochastic-program
   solve; see Section 3.
5. The synthetic network (4 aircraft, 16 flights, 1 day) is too small and
   structurally simple to exercise every interaction the framework
   supports (see Section 4's honest finding). Scaling the network size and
   adding multi-day rotations is listed as follow-on work, not yet done
   here, to keep this change additive and reviewable.
6. The brute-force exact optimizer (`itertools.product` over per-aircraft
   Pareto fronts, then across aircraft) will not scale to a
   realistic-sized network; this was already true before this revision and
   remains an open architectural item for whenever the network size grows
   materially.
