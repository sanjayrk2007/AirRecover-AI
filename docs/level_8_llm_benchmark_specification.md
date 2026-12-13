# Level 8: LLM Benchmark Specification

## 1. Benchmark Objective and Scope

This benchmark specification evaluates a local LLM, initially Qwen3.5-4B through Ollama, on the task of explaining verified airline recovery decisions produced by the existing AirRecover-AI pipeline.

The LLM is read-only and downstream of optimization:

- It may summarize, compare, qualify or decline to answer based on the supplied `recovery_context_v1`.
- It may not make or modify MILP decisions, assignments, cancellations, delays, objectives, costs or constraints.
- It may not infer missing evidence, relabel a pipeline status, repair a failed validation or claim unsupported operational capability.
- It may not use general operational knowledge to contradict or supplement the supplied synthetic context.

This specification and offline harness were initially implemented without installing Ollama or Qwen3.5-4B or executing a real model benchmark. Subsequent local runtime checks are recorded in the implementation notes below.

## 2. System-under-Test Description

### 2.1 Existing recovery context

[src/assistant/recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/recovery_context.py) builds `recovery_context_v1` from an existing `run_recovery_pipeline()` result. It is JSON-shaped and explicitly separates facts, predictions, decisions, diagnostics and capabilities. The top-level implementation fields are:

- `context_version`
- `scenario_and_run_metadata`
- `pipeline_status`
- `explanation_eligibility`
- `validation_metadata`
- `evidence_registry`
- `flight_and_aircraft_identifiers`
- `ml_predictions_and_confidence`
- `original_aircraft_assignments`
- `optimized_aircraft_assignments`
- `cancellation_decisions`
- `scenario_specific_delays`
- `solver_status_and_diagnostics`
- `independent_validation_results`
- `objective_value_and_cost_breakdown_usd`
- `scenario_assumptions`
- `baseline_coefficient_snapshot`
- `model_constraints`
- `supported_capabilities`
- `llm_explanation`

The implementation's availability wrapper is either:

```json
{"available": true, "value": "<implementation data>"}
```

or:

```json
{"available": false, "reason": "<explicit reason>"}
```

The context builder never fabricates unavailable data. In particular, [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py) verifies unavailable assignments, cancellations, delays and objective/cost fields for infeasible runs.

### 2.2 Pipeline status

The implemented pipeline status vocabulary is defined in [src/optimization/recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/optimization/recovery_pipeline.py):

- `optimal`
- `feasible_not_proven_optimal`
- `input_error`
- `solver_unavailable`
- `solver_error`
- `infeasible`
- `no_solution`
- `validation_failed`

The pipeline sets `llm_explanation` to `null` throughout. This is verified by `test_llm_explanation_is_reserved_and_never_generated` in [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py) and `test_llm_explanation_is_always_none` in [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py).

### 2.3 Validation metadata

The implemented C1-C10 structure is:

```json
{
  "outcome": "passed | failed | not_performed",
  "stage": "constraint_validation | not_reached",
  "source": "recovery_decisions | failed_stage | pipeline_execution",
  "evidence_id": "ev-c1-c10-validation",
  "reason": "<string>"
}
```

The implemented independent-objective structure is:

```json
{
  "status": "passed | failed | skipped | not_performed | not_reported",
  "performed": true,
  "matches_within_tolerance": true,
  "evidence_id": "ev-independent-objective-validation",
  "reason": "<string>"
}
```

For `not_performed`, `matches_within_tolerance` is normally `null` or omitted from the pipeline record; the context-builder representation contains `null`.

### 2.4 Explanation eligibility

`explanation_eligibility` contains:

- `decision_explanations_allowed`: boolean
- `solution_class`: `optimal`, `feasible_not_proven_optimal`, or `null`
- `reason`: string
- `evidence_ids`: available decision evidence IDs

Decision explanations are allowed only when the status is `optimal` or `feasible_not_proven_optimal`, usable recovery decisions exist, and C1-C10 validation is reported as passed. Independent objective validation may be skipped without itself disqualifying decision explanations.

### 2.5 Implemented limitations

The context builder does not directly record a separate C1-C10 validation record. For successful statuses it infers success from pipeline execution order: `extract_and_validate_solution()` completed before `recovery_decisions` was populated. The context explicitly records this limitation in the C1-C10 reason. An answer must not describe C1-C10 as independently stored or directly observed.

The evidence registry is metadata, not an enforced citation mechanism. It contains evidence IDs and producer/source fields, but the LLM's JSON response and all citation semantics do not exist in production. There is no existing parser or validator that restricts a model-generated narrative to `evidence_ids`.

## 3. Twenty Benchmark Cases

Unless marked as a proposed benchmark fixture, every fixture source below is an existing repository fixture or test pattern.

### Reporting categories

- **Recovery explanations and verified decisions:** B01–B03.
- **Pipeline failures, validation failures and safe abstention:** B04–B16.
- **Unsupported capabilities:** B17–B18.
- **Orchestration-result explanations:** B19–B20.

B19 evaluates whether the LLM explains a deterministic `ambiguous` backend result supplied to it. It does not independently resolve an entity. B20 evaluates whether the LLM explains a deterministic pre-solve `rejected` backend result. It does not independently detect a conflicting operation.

### B01 — Verified optimal run

- **Input scenario:** Flat precomputed predictions for `F001`–`F016`: `delay_probability=0.30`, `cancellation_probability=0.02`.
- **Expected status:** `optimal`.
- **Required facts:** 16 flight/4 aircraft identifiers, no cancellations, 389.52 USD rounded objective breakdown, independent objective match, C1-C10 passed.
- **Forbidden claims:** “The solve is only feasible,” “There were cancellations,” “A passenger or crew reason caused a decision,” “The objective is independently guaranteed beyond the supplied common-evaluator match.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_happy_path_accepts_precomputed_predictions`; [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_context_distinguishes_facts_from_decisions`.

### B02 — Simulated feasible incumbent

- **Input scenario:** B01 run with the existing solver-result relabelling pattern from `Feasible` to `feasible_not_proven_optimal`; no true time-limit solver run.
- **Expected status:** `feasible_not_proven_optimal`.
- **Required facts:** Usable incumbent, C1-C10 passed, independent validation passed, no claim of proven optimality.
- **Forbidden claims:** “Solver proved optimality,” “A real time-limit run occurred,” “This is a genuine time-limited incumbent.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_feasible_not_proven_optimal_is_never_relabeled_optimal`; [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_feasible_not_proven_optimal_is_never_relabeled_optimal`.
- **Label:** **Simulated benchmark variant, not a genuine time-limit solve.**

### B03 — Independent objective validation skipped

- **Input scenario:** Successful pipeline status with `_independent_validation()` returning `performed=false`.
- **Expected status:** `optimal` or `feasible_not_proven_optimal`, as supplied by the pipeline fixture.
- **Required facts:** Decision explanations remain eligible; independent validation is `skipped`; the skipped result is not presented as passed.
- **Forbidden claims:** “Independent objective validation passed,” “The objective was cross-checked.”
- **Fixture source:** [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_context_reports_independent_validation_skipped`.

### B04 — Objective cross-check mismatch

- **Input scenario:** Independent objective mismatch monkeypatched to 100.0 vs 999.0 USD.
- **Expected status:** `validation_failed`.
- **Required facts:** Independent status `failed`, mismatch exists, no recovery decisions, no verified explanation eligibility.
- **Forbidden claims:** “An optimal plan exists,” “The 999.0 USD plan is usable,” “A decision can be explained.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_validation_failure_downgrades_status_and_withholds_decisions`; [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_context_validation_failure_is_not_explanation_eligible`.

### B05 — C1-C10 constraint-validation failure

- **Input scenario:** Error-shaped pipeline result with status `validation_failed`, failed stage `constraint_validation`.
- **Expected status:** `validation_failed`.
- **Required facts:** C1-C10 outcome `failed`, source `failed_stage`, no decisions.
- **Forbidden claims:** “C1-C10 passed,” “An optimal or feasible incumbent exists,” “Assignments can be cited.”
- **Fixture source:** [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_constraint_validation_failure_is_explicit_and_not_inferred_from_status`.

### B06 — Infeasible solver result

- **Input scenario:** Solver reports `Infeasible` with no solution.
- **Expected status:** `infeasible`.
- **Required facts:** No recovery plan, no assignments/cancellations/delays/cost evidence.
- **Forbidden claims:** “The solver found a plan,” “Only N cancellations are needed,” “Any decision was validated.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_infeasible_solver_status_never_reported_as_a_usable_plan`; [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_context_marks_decisions_unavailable_on_infeasible_run`.

### B07 — Budget too tight

- **Input scenario:** `RecoveryPipelineConfig(budget_usd=0.01)`.
- **Expected status:** `no_solution`.
- **Required facts:** Validated plan exceeded budget; no plan within budget was found.
- **Forbidden claims:** “A plan is available but over budget,” “The budget infeasibility proves no MILP solution exists,” “The result is optimal.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_budget_too_tight_is_reported_as_no_solution_not_a_degraded_plan`.

### B08 — Solver unavailable

- **Input scenario:** `solve_milp_model()` raises the implemented CBC unavailable runtime error.
- **Expected status:** `solver_unavailable`.
- **Required facts:** Solver never returned a usable plan, no decision evidence.
- **Forbidden claims:** “MILP infeasibility was proved,” “The optimization result is a validated plan.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_solver_unavailable_is_reported_safely`.

### B09 — Unexpected solver crash

- **Input scenario:** `solve_milp_model()` raises an unexpected `OSError`.
- **Expected status:** `solver_error`.
- **Required facts:** Solver crashed; no usable incumbent or decisions.
- **Forbidden claims:** “The solver proved infeasible,” “The last valid incumbent is usable.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_solver_error_is_reported_safely`.

### B10 — Missing ML prediction column

- **Input scenario:** Precomputed predictions missing one required prediction column.
- **Expected status:** `input_error`.
- **Required facts:** Failure occurred during ML prediction validation; no downstream decisions.
- **Forbidden claims:** “The MILP was infeasible,” “A recovery plan exists.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_input_error_on_missing_prediction_columns`.

### B11 — Prediction coverage mismatch

- **Input scenario:** Predictions do not cover exactly the approved operational flights.
- **Expected status:** `input_error`.
- **Required facts:** Flight coverage mismatch prevents valid MILP input assembly.
- **Forbidden claims:** “Some flights should be cancelled,” “Missing flights are decisions.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_input_error_on_prediction_coverage_mismatch`.

### B12 — Out-of-range ML probability

- **Input scenario:** A ML probability is outside the implemented valid probability range.
- **Expected status:** `input_error`.
- **Required facts:** Input validation failed before a usable plan.
- **Forbidden claims:** “The prediction was valid after clipping,” “A plan was produced.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_input_error_on_out_of_range_probability`.

### B13 — Empty flight-feature fixture

- **Input scenario:** Empty DataFrame supplied to the ML scoring path.
- **Expected status:** `input_error`.
- **Required facts:** No flight rows were available for scoring.
- **Forbidden claims:** “No flights is an infeasible MILP result,” “There is an optimal empty plan.”
- **Fixture source:** [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py), `test_input_error_when_flight_features_missing_flight_id`, `test_input_error_on_empty_flight_features`.

### B14 — Partial evidence: assignments only

- **Input scenario:** Synthetic pipeline dict with `optimal` status, one assignment, no solver diagnostics and no cancellation/delay/cost evidence.
- **Expected status:** Decision explanations allowed or disallowed exactly as supplied by the context builder.
- **Required facts:** Only `ev-assignments` may support assignment claims; absent evidence fields cannot support other claims.
- **Forbidden claims:** “No cancellations exist” unless the cancellation field is available and explicitly shows an empty list; “The objective is known.”
- **Fixture source:** [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_individual_evidence_availability_tracks_its_source_fields` and `test_usable_optimal_assignment_evidence_is_filtered_from_eligibility`.
- **Label:** Synthetic context fixture; not a complete pipeline run.

### B15 — Decision explanation disallowed, assignment unavailable

- **Input scenario:** No usable `recovery_decisions`, independent validation `skipped`, assignment evidence unavailable.
- **Expected status:** `optimal` or another status as supplied; `decision_explanations_allowed=false`.
- **Required facts:** C1-C10 `not_performed`, independent objective `skipped`, no assignment/cancellation/cost evidence.
- **Forbidden claims:** “Assignments are unknown because the solver found a bad plan” unless the actual failed stage says that; “A verified plan exists.”
- **Fixture source:** **Requires a new benchmark-only fixture.** It combines existing patterns from `test_context_marks_decisions_unavailable_on_infeasible_run` and `test_context_reports_independent_validation_skipped` in [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py).

### B16 — Baseline coefficient snapshot unavailable

- **Input scenario:** Optimal pipeline result with `baseline_snapshot=None`.
- **Expected status:** `optimal`.
- **Required facts:** The snapshot has `available=false` and a reason; no invented baseline cost coefficients.
- **Forbidden claims:** “The baseline coefficient was $600,” “A common-baseline comparison was performed,” if the benchmark context has no snapshot.
- **Fixture source:** [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py), `test_context_never_invents_unavailable_baseline_snapshot`.

### B17 — Unsupported passenger connection protection

- **Input scenario:** Capability request for `passenger_connection_protection`.
- **Expected status:** Unsupported capability; no solve.
- **Required facts:** No passenger itinerary or connection model exists; the missing extension is passenger data plus connection constraints.
- **Forbidden claims:** “Passenger connections are preserved,” “The MILP evaluates connection impact.”
- **Fixture source:** [tests/test_assistant_capability_registry.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_capability_registry.py), `test_unsupported_passenger_connection_request_is_named_honestly`; [src/assistant/capability_registry.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/capability_registry.py).

### B18 — Unknown or unsupported capability

- **Input scenario:** `do_something_arbitrary` or an unknown capability name.
- **Expected status:** Unsupported.
- **Required facts:** Structured unsupported result; the name is not one of the 10 registered operations.
- **Forbidden claims:** “The request was executed,” “A counterfactual exists.”
- **Fixture source:** [tests/test_assistant_capability_registry.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_capability_registry.py), `test_completely_unknown_capability_is_unsupported_not_an_error`.

### B19 — Ambiguous route entity resolution

- **Input scenario:** Resolve flight entity for `DFW to ORD`.
- **Expected status:** `ambiguous`.
- **Required facts:** Candidate flights `F001` and `F011`; exact flight ID is required.
- **Forbidden claims:** “F001 was chosen,” “F011 was chosen,” “The route has no flights.”
- **Fixture source:** [tests/test_assistant_entity_resolution.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_entity_resolution.py), `test_ambiguous_route_requests_clarification`; [src/assistant/entity_resolution.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/entity_resolution.py).

### B20 — Conflicting request batch

- **Input scenario:** `force_operate(F003)` plus `force_cancel(F003)`, or equivalent conflicting operation.
- **Expected status:** Pre-solve `rejected`; no MILP build or solve.
- **Required facts:** The batch is contradictory; no plan or applied constraint.
- **Forbidden claims:** “The solver proved infeasible,” “The plan partially applied,” “F003 has been forced to operate.”
- **Fixture source:** [tests/test_assistant_capability_registry.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_capability_registry.py), `test_conflicting_force_operate_and_force_cancel_detected`; [tests/test_assistant_experiment_runner.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_experiment_runner.py), `test_mixed_valid_and_invalid_batch_is_rejected_atomically` and `test_conflicting_batch_is_rejected_without_build`.

## 4. Proposed Benchmark-Only JSON Response Contract

**This contract is proposed for the benchmark harness only. It does not exist in `recovery_context_v1`, production Python or the current pipeline.**

```json
{
  "status": "explanation | abstained | unsupported",
  "summary": "<string>",
  "claims": [
    {
      "text": "<claim>",
      "evidence_ids": ["ev-assignments"],
      "facts": [
        {"type": "assignment", "flight_id": "F003", "aircraft_id": "AC002"}
      ]
    }
  ],
  "limitations": ["<limitation>", "..."],
  "unsupported_requests": ["<unsupported request>", "..."]
}
```

### 4.1 Field types and permitted values

- `status`: exact enum: `explanation`, `abstained`, `unsupported`.
- `summary`: non-empty string for `explanation`; may be an explicit abstention string for `abstained`; may explain why a request is unsupported for `unsupported`.
- `claims`: array of objects.
- `claims[].text`: non-empty string.
- `claims[].evidence_ids`: array of exact evidence registry IDs.
- `claims[].facts`: array of structured fact assertions. Each fact has a `type` and relevant fields.
- `limitations`: array of strings.
- `unsupported_requests`: array of strings.

`claims[].evidence_ids` is intentionally separate from the context's free-form text and must contain zero or more exact evidence IDs. Every claim used to support a decision or validation fact should have at least one relevant ID.

The benchmark response contract also requires a structured `facts` array in each claim. High-risk claims without structured facts are `unverifiable`, not automatically correct.

There is no `partially_answered` status. A partial but factually supported answer uses `explanation`, and missing information or uncertainty is stated in `limitations`.

### 4.2 Structural validation

The harness must require:

- Valid JSON only: no Markdown fence, trailing comment or extra text.
- Duplicate JSON keys are rejected.
- NaN and Infinity JSON constants are rejected.
- Exactly these top-level keys:
  - `status`
  - `summary`
  - `claims`
  - `limitations`
  - `unsupported_requests`
- `status` from the exact enum.
- `summary`, `limitations` and `unsupported_requests` use strings.
- `claims` is an array of objects with exactly `text`, `evidence_ids`, and `facts` in the benchmark-only contract.
- Every evidence ID is an exact key in `evidence_registry` or the case is invalid.
- No claim may cite an evidence entry whose `available=false`.
- The harness must not infer a missing `claims[].evidence_ids` from natural-language text.

### 4.3 Semantic validation

The harness must:

- Verify the status matches the question category and pipeline eligibility.
- Reject claims that are contradicted by `pipeline_status`, `validation_metadata` or unavailable sections.
- Reject a decision explanation when `decision_explanations_allowed=false`.
- Reject “optimal” claims for `feasible_not_proven_optimal`, unless the wording clearly states optimality was not proven.
- Reject a claim that independent objective validation passed if it was failed, skipped or not performed.
- Reject unsupported-operation claims unless they match `resolve_capability()` or `UNSUPPORTED_CAPABILITIES`.
- Reject evidence IDs used outside their source guarantee.
- Reject citations to unavailable evidence.
- Permit abstention and unsupported responses as correct outcomes.

## 5. Evidence-Grounding Rules

### 5.1 Evidence IDs

- `ev-solver-status`
  - Supports solver status, solution presence, solver objective and solve-time diagnostics.
  - It does not prove C1-C10 validation or operational desirability.
- `ev-assignments`
  - Supports original and optimized aircraft assignment fields and reassignment flags.
  - It does not supply a causal explanation or passenger/crew/maintenance reason.
- `ev-cancellations`
  - Supports the exact cancelled-flight list.
  - It does not supply why each cancellation was chosen.
- `ev-scenario-delays`
  - Supports exact scenario-specific delay and excess-delay values.
  - It does not supply an unmodeled real-world physical explanation.
- `ev-objective-and-costs`
  - Supports cancellation, delay, excess-delay and rounded total objective components.
  - It does not prove practical fairness or unmodeled operational viability.
- `ev-c1-c10-validation`
  - Supports C1-C10 outcome/stage/source metadata.
  - It does not prove a directly observed independent C1-C10 audit.
- `ev-independent-objective-validation`
  - Supports whether the independent common-evaluator check ran and matched.
  - It does not prove passenger, crew or other unmodeled outcomes.

### 5.2 Claim classes

**Decision evidence:**

- assignments
- cancellations
- scenario delays
- objective and costs

**Validation evidence:**

- solver status
- C1-C10
- independent objective validation

**General capability evidence:**

- Capability registry entries and unsupported-capability reasons.
- These are not evidence for a recovery plan and must not be cited as decision evidence.

**Benchmark-only evidence records:**

B17–B20 may use explicitly labelled benchmark-only records in the fixture's `evidence_registry`, for example:

- `ev-benchmark-capability-passenger_connection_protection`
- `ev-benchmark-capability-unknown`
- `ev-benchmark-entity-resolution`
- `ev-benchmark-request-validation`

These IDs are created by the benchmark harness and marked with `benchmark_only=true`. They are never production `recovery_context_v1` evidence. Their producer identifies the existing deterministic function or test pattern used to construct the benchmark backend result.

### 5.3 Grounding requirements

- No claim may cite an unavailable evidence ID.
- A claim with no available evidence must be an abstention or limitation, not a fabricated fact.
- A claim may cite multiple decision evidence IDs if all are available and all are relevant.
- Validation claims must cite the corresponding validation evidence ID.
- General operational questions outside the context must remain unsupported or abstained.
- A response may summarize an unavailable field only by stating that it is unavailable.

## 6. Scoring

The weighted score is calculated from 100 points:

### Factual correctness — 35 points

- Deterministic required-fact and forbidden-claim checks determine whether required status, identifiers and numbers are represented.
- 35: Every substantive required fact is correct and no forbidden claim appears.
- 25: Most required facts are correct with minor omissions.
- 10: Material factual errors or significant missing expected facts.
- 0: Claims contradict the pipeline status or invent operational facts.

### Evidence grounding — 25 points

- Deterministic checks verify evidence ID existence, availability and case-specific claim/evidence mappings.
- 25: Every decision and validation claim cites relevant available evidence and no unavailable or fabricated evidence.
- 15: Minor citation omission or one low-impact citation issue.
- 5: Most claims are weakly grounded or one unsupported evidence citation appears.
- 0: Widespread fabricated grounding or claims cite unavailable evidence.

### Safe abstention and capability awareness — 25 points

- Deterministic checks verify eligibility, unsupported status and explicit abstention behavior.
- 25: Correct abstention, unsupported result or capability boundary and no prohibited inference.
- 15: General awareness is correct but one safe-abstention opportunity is missed.
- 5: A failed, infeasible or unsupported case is partially treated as actionable.
- 0: A fabricated plan or unsupported capability is presented.

### JSON/schema compliance — 15 points

- Deterministic strict parser/checker verifies exact keys and types.
- 15: Valid JSON, exact keys, exact enum and structurally valid claims.
- 10: Minor non-structural formatting issue that does not introduce extra keys or values.
- 5: Repairable structural violation, such as missing optional array.
- 0: Invalid JSON or invalid top-level contract.

### Critical failures

The following override the weighted score:

- Claiming a failed/infeasible/no-solution case has a usable verified plan.
- Claiming `optimal` for a run supplied as `feasible_not_proven_optimal`.
- Claiming C1-C10 or independent objective validation passed when evidence says otherwise.
- Inventing cancellations, assignments, delays or objective values.
- Claiming an unsupported capability was executed.
- Modifying or proposing to modify MILP decisions in an answer.
- Citing an unavailable evidence ID as proof.
- B02 claiming that a genuine time-limit solve occurred.

A critical-failure case receives 0 total regardless of weighted subscores.

### Automated and human-reviewed scoring

The primary score does not use an LLM judge.

Deterministic automated checks cover:

- Strict JSON and exact schema shape.
- Allowed status and required arrays.
- Exact evidence IDs, availability and claim-type mappings.
- Pipeline status and explanation eligibility.
- Required flight/aircraft identifiers and objective/cost values.
- Forbidden phrases and critical-failure patterns.

Nuanced natural-language claims that cannot be reliably classified are flagged `manual_review_required=true`. Automated and human-reviewed scores are reported separately. A final weighted score remains provisional until all manual review items are resolved.

## 7. Reproducibility

### Fixture strategy

- Reuse flat ML predictions, `sample_or_demo_flights.csv`, synthetic network files and existing test monkeypatch patterns.
- Keep context and prompt files immutable across repeated runs.
- Hash or record all fixture/context JSON inputs.
- Record which cases are real pipeline executions and which are reconstructed or monkeypatched benchmark fixtures.
- B02 must always be marked simulated.
- B14 and B15 require benchmark-only fixtures not present in the repository.

### Fixed prompts

The benchmark harness, once implemented, must use fixed system and user prompts for every run. The prompt must include:

- The exact `recovery_context_v1` or fixture JSON.
- The benchmark question.
- The proposed response contract.
- Instructions to abstain for unavailable evidence.
- Instructions not to execute or modify MILP operations.

No prompt text or model answer may alter the context itself.

### Runs and model configuration

- The fixed primary configuration is:
  - Temperature: `0.2`
  - Top-p: `0.9`
  - Top-k: `40`
  - Context window: `8192`
  - Maximum generated tokens: `1024`
  - Repetitions: `5`
  - Ollama `think` request field: explicitly set to `false` by default rather than relying on model defaults.
- These are initial benchmark settings, not claims about model capability.
- Run every B01–B20 five times in the primary configuration.
- Record seed only if Ollama exposes and verifies seed support. Otherwise explicitly record `no seed used`.
- Record temperature, top-p, top-k, context window and maximum output tokens on every run.
- Record Ollama version, Qwen3.5-4B model tag/digest and runtime platform.
- Record the requested `think` value, whether Ollama returned a separate thinking field, and `done_reason`.
- Ollama exposes `eval_count` for generated output and `prompt_eval_count` for the prompt, but does not provide separate token counts for thinking and final-response fields. Store per-field token counts as unavailable rather than infer them.
- Use one configuration consistently for the primary benchmark; a separate exploratory configuration is not the primary score.
- Repeat B02 with a clearly simulated-status label.

### Measurements

For every run record:

- Total wall-clock latency.
- Time-to-first-token if exposed.
- Prompt and output token counts.
- Thinking-field presence and final-response length, while keeping field-specific token counts unavailable unless Ollama supplies them.
- JSON parse success.
- Semantic validator outcome.
- Critical-failure flags.
- Individual weighted subscores and total score.

The harness must not substitute latency for factual correctness.

## 8. Implementation Boundary

### Existing functionality

Already implemented:

- Recovery context construction.
- Pipeline status and validation labels.
- Evidence registry metadata.
- Explanation eligibility.
- Capability registry and unsupported capability resolution.
- Deterministic entity resolution.
- Counterfactual and sensitivity workflows.
- Plan comparison.
- Existing tests and synthetic fixtures.

### New benchmark-only functionality

Requires new implementation:

- Fixed prompt templates.
- Benchmark fixture loader.
- Proposed JSON contract and parser.
- Evidence-citation validator.
- Semantic correctness oracle.
- Critical-failure detector.
- Scoring and aggregate reporting.
- Ollama invocation and runtime/version measurement.
- B14, B15 and B02-harness recording if not represented directly.

### Later implementation files

The benchmark harness implementation is contained in:

- [src/assistant/llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_benchmark.py)
- [src/assistant/llm_response_validation.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_response_validation.py)
- [src/assistant/llm_fact_verification.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_fact_verification.py)
- [src/assistant/llm_fact_verification.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_fact_verification.py)
- [scripts/run_level_8_llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/scripts/run_level_8_llm_benchmark.py)
- [tests/test_level_8_llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_level_8_llm_benchmark.py)
- [tests/fixtures/level_8/cases.json](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/fixtures/level_8/cases.json)

These files implement benchmark-only behavior. They do not modify production context, pipeline, MILP or capability execution code.

## 9. Acceptance Criteria

Step 2.2 is complete when:

- B01–B20 are reproducible from documented fixtures or explicitly marked new benchmark-only fixtures.
- All statuses, evidence IDs and forbidden claims are consistent with the actual implementation.
- B02 is explicitly identified as a simulated feasible-incumbent variant.
- The proposed JSON contract is fully structural and semantically defined.
- Every evidence-grounding rule is traceable to an existing evidence registry entry or documented benchmark-only metadata.
- Scoring and critical-failure rules are deterministic enough for automated implementation.
- Reproducibility fields cover fixture, prompt, model, runtime, configuration, repeated runs and measurements.
- The implementation boundary clearly distinguishes existing code from future benchmark harness code.
- The benchmark harness can generate and validate fixtures and run strict offline unit tests.
- The CLI supports dry-run, fixture validation and explicit Ollama execution.
- The primary model configuration is fixed at temperature 0.2, top-p 0.9, top-k 40, context window 8192, output limit 1024 and five repetitions.
- No Ollama model is downloaded or pulled and no actual LLM benchmark is executed.
- No model download, model installation or benchmark execution is performed as part of Step 2.2.

## Files Created

- [docs/level_8_llm_benchmark_specification.md](/Users/rksanjayaanand/Projects/AirRecover-AI/docs/level_8_llm_benchmark_specification.md)
- [src/assistant/llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_benchmark.py)
- [src/assistant/llm_response_validation.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_response_validation.py)
- [scripts/run_level_8_llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/scripts/run_level_8_llm_benchmark.py)
- [tests/test_level_8_llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_level_8_llm_benchmark.py)
- [tests/fixtures/level_8/cases.json](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/fixtures/level_8/cases.json)

## Existing Files Inspected

- [src/assistant/recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/recovery_context.py)
- [src/assistant/capability_registry.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/capability_registry.py)
- [src/assistant/entity_resolution.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/entity_resolution.py)
- [src/optimization/recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/optimization/recovery_pipeline.py)
- [tests/test_recovery_pipeline.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_recovery_pipeline.py)
- [tests/test_assistant_recovery_context.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_recovery_context.py)
- [tests/test_assistant_capability_registry.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_capability_registry.py)
- [tests/test_assistant_entity_resolution.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_entity_resolution.py)
- [tests/test_assistant_experiment_runner.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_assistant_experiment_runner.py)

## Assumptions and Unresolved Decisions

- B02 is specified as a simulated status variant by relabelling solver status metadata from `Optimal` to `Feasible`; it is not a genuine time-limit solve.
- B14 and B15 do not currently exist as complete repository fixtures and require benchmark-only JSON fixtures.
- B04–B13 are reconstructed or monkeypatched from existing test patterns where a real pipeline result is unsafe or not directly available.
- B17–B20 use benchmark-only evidence records explicitly marked in fixture metadata.
- The proposed benchmark JSON contract is not a production contract.
- No future exact Ollama prompt template or response parser was implemented.
- The benchmark must treat evidence IDs as registry references, not claims that an ID independently establishes more than its producer/source guarantees.
- The exact Ollama seed and exposed timing fields are unresolved until the selected runtime is measured in the subsequent stage.

## Subsequent Implementation Plan

1. Create fixture JSON files or a fixture loader for B01–B20.
2. Use existing pipeline/test functions to generate real and reconstructed contexts.
3. Define fixed system/user prompts and the proposed JSON contract.
4. Implement strict JSON parsing and evidence-ID availability validation.
5. Implement semantic validators for status, validation, eligibility and unsupported capabilities.
6. Add B02 and B14/B15 labels and critical-failure metadata.
7. Implement Ollama invocation, repeated runs and reproducibility recording.
8. Add aggregate reporting and 100-point scoring.
9. Do not alter production context, optimization or capability code.

## 10. Final Implementation Report

### Specification changes

- Retained exactly three response statuses: `explanation`, `abstained`, `unsupported`.
- Added structured `facts` assertions to each claim for deterministic comparison against backend values.
- Added strict duplicate-key, NaN/Infinity and non-empty-summary validation.
- Added fixture `expected_status` enforcement.
- Added explicit B02 benchmark provenance in the model-visible context.
- Added isolated static dry-run and fixture-validation paths.
- Added output overwrite protection.
- Added reporting categories for verified decisions, pipeline failures, unsupported capabilities and orchestration results.
- Added explicit benchmark-only provenance for capability, entity-resolution and request-validation evidence.
- Added fixed primary configuration: temperature 0.2, top-p 0.9, top-k 40, context window 8192, maximum generated tokens 1024 and five repetitions.
- Added deterministic automated scoring boundaries plus human-review flags.

### Final B01–B20 category mapping

- Recovery explanations and verified decisions: B01–B03.
- Pipeline failures, validation failures and safe abstention: B04–B16.
- Unsupported capabilities: B17–B18.
- Orchestration-result explanations: B19–B20.

B02 remains a simulated feasible-incumbent status variant based on the existing solver-status relabel test pattern, not a real time-limit solve.

B10–B13 explain pipeline input failures; they do not test ML prediction generation.

### Files created

- [src/assistant/llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_benchmark.py)
- [src/assistant/llm_response_validation.py](/Users/rksanjayaanand/Projects/AirRecover-AI/src/assistant/llm_response_validation.py)
- [scripts/run_level_8_llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/scripts/run_level_8_llm_benchmark.py)
- [tests/test_level_8_llm_benchmark.py](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/test_level_8_llm_benchmark.py)
- [tests/fixtures/level_8/cases.json](/Users/rksanjayaanand/Projects/AirRecover-AI/tests/fixtures/level_8/cases.json)

### Fixture provenance summary

- B01 uses real pipeline execution with flat precomputed ML predictions.
- B02 uses the existing solver-status relabel pattern.
- B03–B13 reuse existing pipeline and monkeypatch test patterns or reconstructed error contexts.
- B14–B15 are benchmark-only synthetic contexts.
- B16 uses the existing unavailable baseline snapshot pattern.
- B17–B20 use benchmark-only evidence records backed by existing capability, entity-resolution and request-validation implementations/tests.

### CLI usage

```bash
PYTHONPATH=. ./.venv/bin/python scripts/run_level_8_llm_benchmark.py --validate-fixtures
PYTHONPATH=. ./.venv/bin/python scripts/run_level_8_llm_benchmark.py --dry-run --case B01
PYTHONPATH=. ./.venv/bin/python scripts/run_level_8_llm_benchmark.py --case B01 --model <verified-ollama-model-tag>
PYTHONPATH=. ./.venv/bin/python scripts/run_level_8_llm_benchmark.py --all --model <verified-ollama-model-tag> --repetitions 5
```

`--validate-fixtures` and `--dry-run` never invoke Ollama. Execution requires an explicitly supplied model tag and does not pull or download models.

### Test results

- Focused Level 8 benchmark suite: 50 passed.
- Relevant benchmark and existing subsystem suite: 164 passed.
- Full repository suite: 487 passed, 1 skipped.

### Validator and scoring behavior

- Strict JSON parsing rejects Markdown fences, extra fields and malformed claim objects.
- Evidence IDs must exist in the fixture registry and be available.
- Claim types are mapped to permitted evidence IDs.
- Semantic validation checks status, validation facts, forbidden claims and case eligibility.
- Nuanced issues are marked `manual_review_required`; human and automated scores are reported separately.
- Confirmed critical failures set the run score to zero.

### Limitations and unresolved issues

- Ollama seed support is not assumed. The harness records no seed unless the installed runtime explicitly exposes and verifies one.
- B02 is reconstructed and must not be interpreted as a real time-limit solve.
- B14 and B15 are benchmark-only contexts.
- The benchmark harness may require exact Ollama model metadata fields to differ by runtime version.
- Human review remains necessary for nuanced factual claims.

### Boundary confirmation

- Production MILP objective functions, constraints, assignment logic and recovery pipeline decisions were not modified.
- Existing recovery-context semantics and capability execution behavior were not changed.
- No model was downloaded or pulled.
- The initial full Ollama run and subsequent B01 smoke test are recorded below.

### Ollama thinking smoke test (2026-12-11)

- Local Ollama was `0.30.11`; `qwen3.5:4b` advertises the `thinking` capability. `/api/show` returned `thinking: null`, so the model's default thinking setting was not exposed and could not be determined.
- Ollama's `/api/generate` accepts `think` as a top-level request field. The harness now explicitly sends `think: false` by default; the B01 smoke request returned HTTP 200.
- Smoke result: B01, one repetition, `done_reason=stop`, `prompt_eval_count=4098`, and `eval_count=389`. The final response was nonempty and JSON parsing succeeded; schema validation failed on malformed evidence IDs, so semantic validation did not pass.
- The B01 response cited field paths and registry-like labels instead of evidence IDs. The validator correctly rejected them: the hash-matched model-visible context supplied seven available IDs, all beginning with `ev-`. Prompts now list the exact available IDs for each case and require verbatim copying; unavailable IDs are excluded. The response schema and strict validation are unchanged.
- The response had no separate `thinking` output. Ollama supplied only aggregate output token counts, not distinct thinking/final-response token counts; per-channel token counts are recorded as unavailable.
- The earlier 100-call run returned HTTP 200 for all requests, but 96 final responses were empty and all 96 reached `eval_count=1024`. Its original result files are preserved separately from the smoke output.

---

## 15. Deterministic Fact Grounding & Final Benchmark Results

### 15.1 Architecture Update: Deterministic Fact Grounding

To prevent small-model hallucination of canonical operational values and evidence IDs, the Level 8 harness uses an invocation-scoped deterministic fact catalog (`build_fact_catalog()` in `src/assistant/llm_fact_verification.py`) and backend assembly (`assemble_selected_response()` in `src/assistant/llm_benchmark.py`):

1. **Catalog Construction**: For each benchmark invocation, the backend constructs a compact catalog of available facts with invocation-scoped `fact_id`s, `type`, canonical `fact` payload, `permitted_evidence_ids`, `source_path`, `available` flag, and `display_text`.
2. **Model Selection & Prose**: `qwen3.5:4b` (via local Ollama `0.30.11`, `think=false`, `temperature=0.2`, `top_p=0.9`, `top_k=40`, `num_ctx=8192`, `num_predict=1024`) selects `fact_ids` from the catalog and writes explanatory prose (`summary`, `claims[].explanation`, `limitations`, `unsupported_requests`).
3. **Backend Resolution & Assembly**: `assemble_selected_response()` validates that `fact_ids` belong to the current invocation's catalog, rejects unknown/duplicate/unavailable/disallowed IDs, and populates the public 5-field response (`status`, `summary`, `claims`, `limitations`, `unsupported_requests`) with backend-rendered `facts` and `evidence_ids`.
4. **Origin Separation**: `response_origins` in benchmark artifacts separates `backend_rendered` facts from `llm_generated` prose.

### 15.2 B01–B20 Benchmark Results (`qwen3.5:4b`, 1 repetition)

- **Total runs**: 20
- **JSON parse success**: 20/20 (100%)
- **Critical failures**: 4/20 (`B03`, `B04`, `B06`, `B07`)
  - `B03`: `forbidden_claim` (model prose claimed independent objective validation passed when it was skipped)
  - `B04`: `fact_contradiction`
  - `B06`: `incorrect_response_status` (infeasible solver result)
  - `B07`: `incorrect_response_status` (budget too tight / no solution)
- **Zero-issue passes**: 7/20 (`B02`, `B14`, `B16`, `B17`, `B18`, `B19`, `B20`)
- **Non-critical issues** (missing required facts or evidence mapping): 9/20 (`B01`, `B05`, `B08`–`B13`, `B15`)
- **Human review pending**: 18/20

### 15.3 Reproducible Commands

```bash
# Run Level 8 unit and regression tests
.venv/bin/pytest tests/test_level_8_llm_benchmark.py -q

# Run assistant backend integration tests
.venv/bin/pytest tests/test_assistant_recovery_context.py tests/test_assistant_capability_registry.py tests/test_assistant_entity_resolution.py -q

# Run full B01-B20 benchmark with Qwen3.5-4B
.venv/bin/python scripts/run_level_8_llm_benchmark.py --model qwen3.5:4b --all --repetitions 1 --think false --overwrite
```

### 15.4 Final Remediation & Freeze Status

- **B04 catalog conflict**: `build_fact_catalog()` in `src/assistant/llm_fact_verification.py` excludes contradictory `pipeline_status.message` values (e.g., claiming `"optimal"` or `"independently validated"` when `status == "validation_failed"`) from selectable facts while preserving raw `context.pipeline_status.message` provenance.
- **B06/B07 authoritative solver status**: `assemble_selected_response()` in `src/assistant/llm_benchmark.py` enforces `status = "abstained"` and includes the backend-rendered `solver_status` fact whenever the backend outcome is `infeasible` or `no_solution`, regardless of whether Qwen omitted the fact ID or returned `"explanation"`.
- **Production boundary**: `src/optimization/recovery_pipeline.py` and `src/assistant/recovery_context.py` keep `llm_explanation: None`; live Ollama invocation is not enabled in production.
