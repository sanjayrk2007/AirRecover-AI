# Level 7: Deterministic Backend Foundation for an Interactive Operations Assistant

## Status

This document describes `src/assistant/`, a new package built on top of the
existing, unmodified MILP v1.0 pipeline (`src/optimization/recovery_pipeline.py`,
`milp_inputs.py`, `milp_model.py`, `milp_arcs.py`, `common_objective_evaluator.py`).
**No existing optimization module was modified.** This package only adds a new,
separate orchestration/validation layer on top of what already exists.

## Architecture

```
ML predictions --> Disruption scenario --> Existing MILP v1.0 --> Structured
recovery context --> Capability registry --> Validated operations -->
Results and explanations (narrative explanation itself is OUT OF SCOPE here;
`llm_explanation` stays None throughout, exactly as in recovery_pipeline.py).
```

New modules, all under `src/assistant/`:

| Module | Requirement | Purpose |
|---|---|---|
| `capability_registry.py` | B, J | The 10 supported operations, parameter validation, and the explicit list of unsupported capabilities with reasons. Also holds the C1-C11 constraint reference used by the context builder. |
| `recovery_context.py` | A | Builds one structured, serializable context from an existing `run_recovery_pipeline()` result. Distinguishes facts / predictions / decisions and never invents missing data. |
| `experiment_runner.py` | C, D | Isolated counterfactual runner (fresh model per experiment, additive constraints only) and the exact baseline objective-coefficient snapshot. |
| `sensitivity.py` | E, H | The 5 cancellation-penalty sensitivity experiments (+10%..+50%), each a full `assemble_milp_inputs` + `build_milp_model` rebuild, plus stability analysis across consecutive penalty levels. |
| `plan_comparison.py` | F, G | Common-baseline cost evaluation (via the existing `evaluate_common_usd_objective`) and a structured two-plan comparison. |
| `entity_resolution.py` | I | Conservative, deterministic flight/aircraft ID and route resolution. No LLM involved. |

## Supported operations

Registered in `capability_registry.CAPABILITIES`:

1. `force_operate(flight_id)` -- additive constraint `y[i] = 0`.
2. `force_cancel(flight_id)` -- additive constraint `y[i] = 1`.
3. `retain_original_aircraft(flight_id)` -- additive constraint `x[i, original_aircraft] = 1`
   (rejected before solving if the original aircraft is not in the compatibility matrix).
4. `require_aircraft(flight_id, aircraft_id)` -- additive constraint `x[i,k] = 1`
   (rejected before solving if the pair is incompatible).
5. `prohibit_assignment(flight_id, aircraft_id)` -- additive constraint `x[i,k] = 0`
   (a documented no-op, not an error, if the pair was already incompatible).
6. `max_cancellations(max_count)` -- additive constraint `sum_i y[i] <= max_count`.
7. `set_cancellation_penalty(cancellation_cost_usd)` -- **rebuild-required**: changes an
   objective coefficient that the frozen Big-M derivation (`D_iw_max`) depends on.
8. `set_delay_penalty(delay_cost_per_min_usd)` -- **rebuild-required**, same reason as (7).
   (Implemented analogously to (7) in `sensitivity.py`'s pattern; only the cancellation-cost
   rebuild path is exercised by the required 5-run sensitivity sweep in this delivery.)
9. `run_sensitivity_experiments` -- orchestration: `sensitivity.run_cancellation_penalty_sensitivity`.
10. `compare_recovery_plans` -- orchestration: `plan_comparison.compare_recovery_plans`.

Unsupported, with the missing data/model extension named explicitly (never pretended to exist):
`passenger_connection_protection`, `crew_scheduling`, `maintenance_scheduling`,
`ferry_flights`, `airport_curfews`, `arbitrary_new_constraint`.

## Counterfactual workflow (capabilities 1-6)

```python
from src.optimization.milp_inputs import assemble_milp_inputs
from src.assistant.experiment_runner import run_counterfactual, snapshot_baseline_coefficients

inputs = assemble_milp_inputs(ml_predictions)          # same inputs as the original run
baseline_snapshot = snapshot_baseline_coefficients(inputs)

result = run_counterfactual(inputs, [
    {"capability": "force_operate", "params": {"flight_id": "F003"}},
    {"capability": "max_cancellations", "params": {"max_count": 2}},
])
# result.status in {"optimal", "feasible_not_proven_optimal", "infeasible", "no_solution", "rejected"}
```

Each call builds a **fresh** PuLP model from the same `inputs` object; `inputs` itself (a plain
dataclass of DataFrames) is never mutated, so the original recovery result computed from the
same `inputs` is unaffected by any number of subsequent counterfactuals. Requests are validated
(unknown IDs, incompatible assignments, conflicting restrictions such as `force_operate` +
`force_cancel` on the same flight) **before** the solver is ever invoked.

## Sensitivity workflow (capability 7, requirement E/F/H)

```python
from src.assistant.sensitivity import run_cancellation_penalty_sensitivity, analyze_sensitivity_stability

records = run_cancellation_penalty_sensitivity(
    ml_predictions,
    base_cancellation_cost_usd=baseline_snapshot["uniform_cancellation_cost_usd"],
    baseline_snapshot=baseline_snapshot,
)
stability = analyze_sensitivity_stability(records)
```

Each of the 5 records is an **independent** `assemble_milp_inputs` + `build_milp_model` +
`solve_milp_model` + `extract_and_validate_solution` run at `cancellation_cost_usd * (1 + f)`
for `f in (0.10, 0.20, 0.30, 0.40, 0.50)`. This follows the exact rebuild pattern already used
and tested in `scripts/run_cost_sensitivity.py` (patching the three `milp_inputs` loader
functions via `unittest.mock.patch.object`), reused rather than re-invented.

**Documented limitation**: `patch.object` mutates process-wide module state for the duration
of the `with` block. `sensitivity.py` serializes every rebuild behind a module-level
`threading.Lock` so concurrent calls in a future multi-request service cannot interleave and
contaminate each other's in-memory overrides. A cleaner fix would require changing
`assemble_milp_inputs`'s public signature to accept the three parameter frames directly
(dependency injection) -- out of scope here since the MILP input-assembly entrypoint is frozen.

Each record's own objective (under its OWN inflated coefficients) and its common-baseline cost
(under the ORIGINAL coefficients, via `plan_comparison.evaluate_against_baseline`) are reported
**separately** -- never compared as if they were the same cost function (requirement F).

`analyze_sensitivity_stability` reports which assignments/cancellations change between each
consecutive penalty level and states plainly when decisions have **not** stabilized within the
tested range -- it never infers stability merely because objective values rose monotonically.

## Common-baseline cost evaluation

`plan_comparison.evaluate_against_baseline(plan_df, scenario_weights, baseline_snapshot)` wraps
the existing `common_objective_evaluator.evaluate_common_usd_objective`, feeding it the EXACT
`uniform_cancellation_cost_usd` / `uniform_delay_cost_per_min_usd` /
`uniform_max_permitted_delay_min` from the baseline snapshot (never the evaluator's own
defaults). It refuses outright (raises `ValueError`) if the original network's costs were not
uniform, since the evaluator's scalar-cost assumption would not hold.

## Solver status interpretation

Identical contract to `recovery_pipeline.py`, reused unchanged by every new module:

- `optimal` -- solved to proven optimality AND independently re-validated (C1-C10 + objective
  cross-check).
- `feasible_not_proven_optimal` -- a validated, feasible incumbent at the time limit; optimality
  not proven. Never relabeled `optimal`.
- `infeasible` -- the solver proved no feasible plan exists under the given restrictions.
  Reported honestly; constraints are never silently relaxed and no plan is fabricated.
- `no_solution` / `solver_error` -- the solver terminated without a usable incumbent (time limit
  with no feasible solution found, solver crash, or solver unavailable).
- `rejected` -- the requested restriction(s) failed pre-solve validation (unknown ID,
  incompatible assignment, conflicting requests); the solver was never invoked.

## Unsupported capabilities

Calling `capability_registry.resolve_capability("passenger_connection_protection")` (or any of
the other five named limitations, or any unrecognized name) returns
`{"supported": False, "reason": "..."}` naming exactly what data or model extension would be
required -- never a fabricated result.

## Entity resolution

`entity_resolution.resolve_entity("flight" | "aircraft", query, inputs)`:
- exact `flight_id` / `aircraft_id` -> resolved
- a unique `ORIGIN-DESTINATION` / `ORIGIN to DESTINATION` route match -> resolved
- more than one match -> `ambiguous`, with the candidate list, asking for the exact ID
- no match -> `unknown`
- an entity type outside `{"flight", "aircraft"}` -> `unsupported_entity_type`

No LLM is used to make the resolution decision.

## Tests and how to run them

```bash
pip install --break-system-packages -r requirements.txt
# CBC solver must be installed system-wide for PuLP's COIN_CMD backend, e.g.:
#   apt-get install -y coinor-cbc
python3 -m pytest tests/ -q
```

New test files (58 tests, all passing alongside the full existing 273-test suite -- 331 passed,
1 skipped, no regressions):

- `tests/test_assistant_capability_registry.py`
- `tests/test_assistant_entity_resolution.py`
- `tests/test_assistant_experiment_runner.py`
- `tests/test_assistant_sensitivity.py`
- `tests/test_assistant_plan_comparison.py`
- `tests/test_assistant_recovery_context.py`

## Known limitations / explicitly out of scope

- Passenger connection protection, crew scheduling, maintenance scheduling, ferry flights, and
  airport curfews are all explicitly unsupported (requirement J) -- see
  `UNSUPPORTED_CAPABILITIES` in `capability_registry.py`.
- `set_delay_penalty` is registered and validated identically to `set_cancellation_penalty`, but
  only the cancellation-penalty rebuild path (`sensitivity.assemble_inputs_with_cancellation_penalty`
  / `run_penalty_experiment`) is implemented and exercised by the required 5-run sweep in this
  delivery. A `delay_cost_per_min_usd` rebuild would follow the identical pattern (a second
  patched loader) but was not separately implemented since requirement E specifically scopes the
  5-run sweep to the cancellation penalty.
- The `patch.object`-based rebuild is process-global state, serialized behind a lock rather than
  made fully concurrency-safe by construction (see "documented limitation" above).
- Common-baseline cost evaluation requires a uniform per-flight cost network (true for the
  current approved synthetic network); it is refused, not silently skipped-with-a-wrong-answer,
  if that assumption does not hold.
- `llm_explanation` is never populated anywhere in this package, matching
  `recovery_pipeline.py`'s existing contract.
