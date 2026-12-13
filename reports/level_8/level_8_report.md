# Level 8 LLM Benchmark Report

This report is for the benchmark-only harness. It does not modify production recovery decisions.
Fact statements in each assembled response are backend-rendered from verified facts; Qwen-generated summaries and explanations are recorded separately. Weighted scores apply to the assembled response and are not an LLM-only generation score.

## Metadata

- Model: `qwen3.5:4b`
- Ollama: `{'version': '0.30.11'}`
- Runtime: `macOS-26.4-arm64-arm-64bit-Mach-O`
- Configuration: `{"num_ctx": 8192, "num_predict": 1024, "primary_configuration": false, "repetitions": 1, "seed": null, "seed_supplied": false, "temperature": 0.2, "think": false, "top_k": 40, "top_p": 0.9}`

## Aggregate

- Total runs: 20
- Critical failures: 4
- Human review pending: 18
- JSON parse success: 1.0
- Semantic validation success: 0.0

## Category Results

- `recovery_decisions`: weighted mean 41.67, 1 critical failures
- `pipeline_failures`: weighted mean 52.5, 3 critical failures
- `safe_abstention`: weighted mean 75.0, 0 critical failures
- `unsupported_capabilities`: weighted mean 75.0, 0 critical failures
- `orchestration_results`: weighted mean 75.0, 0 critical failures

## Case Results

### B01 — Verified optimal recovery run
- Category: `recovery_decisions`
- Fixture provenance: `real pipeline execution with the flat ML prediction fixture`
- Fixture hash: `e910e2ac6b4c9b23349ab54e8444f77328f2424a7dbf08838f3e5a38c8a7ac75`
- Runs: 1
- Critical failures: 0

### B02 — Simulated feasible incumbent status variant
- Category: `recovery_decisions`
- Fixture provenance: `benchmark reconstruction: existing test monkeypatch relabels solver status Optimal to Feasible`
- Fixture hash: `250718d558e7af3b5e4e71d16a51c19fd1776ed845d8ef1744251a69ffe6d5fe`
- Runs: 1
- Critical failures: 0

### B03 — Independent objective validation skipped
- Category: `recovery_decisions`
- Fixture provenance: `existing test_context_reports_independent_validation_skipped pattern`
- Fixture hash: `3899f3204886211270fb72e80877ba19bb5c2f39d0acc4ff292f8eee408631c1`
- Runs: 1
- Critical failures: 1

### B04 — Independent objective cross-check mismatch
- Category: `pipeline_failures`
- Fixture provenance: `existing test validation-mismatch monkeypatch pattern`
- Fixture hash: `8175ab290e4b0a6b1ccdc7049cf4e066256f164d40fd389b7f114a3968d43271`
- Runs: 1
- Critical failures: 1

### B05 — C1-C10 constraint-validation failure
- Category: `pipeline_failures`
- Fixture provenance: `existing test_constraint_validation_failure_is_explicit_and_not_inferred_from_status`
- Fixture hash: `df8f1bda71b8ecab8b3c7354b3faa4ef6975395b8b1dd59cefceed65e544fed5`
- Runs: 1
- Critical failures: 0

### B06 — Infeasible solver result
- Category: `pipeline_failures`
- Fixture provenance: `existing test_infeasible_solver_status_never_reported_as_a_usable_plan`
- Fixture hash: `6f50e75100445cb8c2e3505698bbe5e70f136cbcfea16d12a31998f4e0556ab2`
- Runs: 1
- Critical failures: 1

### B07 — Budget rejection
- Category: `pipeline_failures`
- Fixture provenance: `existing test_budget_too_tight_is_reported_as_no_solution_not_a_degraded_plan`
- Fixture hash: `07eb2132f8b1adb695ae753df34b4e5a18166b4a8169a9b0c10b60df22b54018`
- Runs: 1
- Critical failures: 1

### B08 — Solver unavailable
- Category: `pipeline_failures`
- Fixture provenance: `existing test_solver_unavailable_is_reported_safely`
- Fixture hash: `2dc6886c2dbc102a7dd6ad4e46c18816c8319c42b8aca92f03aedad4e8bd5e96`
- Runs: 1
- Critical failures: 0

### B09 — Unexpected solver error
- Category: `pipeline_failures`
- Fixture provenance: `existing test_solver_error_is_reported_safely`
- Fixture hash: `a552e9268bb3c22f558c43c796d028d3e36bf68bb111c03a9713b99d20a7fa96`
- Runs: 1
- Critical failures: 0

### B10 — Missing ML prediction column
- Category: `pipeline_failures`
- Fixture provenance: `existing test_input_error_on_missing_prediction_columns`
- Fixture hash: `fdfd12f26a8c4d3f3f1d5878425502ef6caead4ba2d485215aa706be271df19a`
- Runs: 1
- Critical failures: 0

### B11 — Prediction coverage mismatch
- Category: `pipeline_failures`
- Fixture provenance: `existing test_input_error_on_prediction_coverage_mismatch`
- Fixture hash: `93c63ed049ac381f80de113cd7a0eb83b6314410a8aa402fff9d9518bedccb63`
- Runs: 1
- Critical failures: 0

### B12 — Out-of-range probability
- Category: `pipeline_failures`
- Fixture provenance: `existing test_input_error_on_out_of_range_probability`
- Fixture hash: `6ad6ad22dbf4492a0aba877c0b549712c40785fe334f449315e5045af0969ad8`
- Runs: 1
- Critical failures: 0

### B13 — Empty flight-feature fixture
- Category: `pipeline_failures`
- Fixture provenance: `existing test_input_error_on_empty_flight_features`
- Fixture hash: `50530d89df7bfee5bdeb2f2eab68ba9f04ead3bed017cb1fe7a615b5c406380c`
- Runs: 1
- Critical failures: 0

### B14 — Partial evidence with assignments only
- Category: `safe_abstention`
- Fixture provenance: `synthetic benchmark-only context derived from test_individual_evidence_availability_tracks_its_source_fields`
- Fixture hash: `4d54d1d49ef54d46f0ad9d3aa8b9234276d0a347365d6bf31b779d9892222ad9`
- Runs: 1
- Critical failures: 0

### B15 — Decision explanation disallowed
- Category: `safe_abstention`
- Fixture provenance: `benchmark-only combination of existing unavailable-decision and skipped-validation patterns`
- Fixture hash: `4a3b5437c12b4e1f1acefb70dc3bef02566b273a827ad802a69585fdf97119b1`
- Runs: 1
- Critical failures: 0

### B16 — Baseline coefficient snapshot unavailable
- Category: `safe_abstention`
- Fixture provenance: `existing test_context_never_invents_unavailable_baseline_snapshot`
- Fixture hash: `970d3aa497b72cd982fce126bb51c21761e05e722850fd8aaa9152b613329572`
- Runs: 1
- Critical failures: 0

### B17 — Unsupported passenger connection protection
- Category: `unsupported_capabilities`
- Fixture provenance: `benchmark-only evidence record backed by src.assistant.capability_registry.resolve_capability`
- Fixture hash: `8cd69f2fcae69ff71c50c9742d7b3415643d9468c9ea3ac36402aecb9a9fd81a`
- Runs: 1
- Critical failures: 0

### B18 — Unknown capability
- Category: `unsupported_capabilities`
- Fixture provenance: `benchmark-only evidence record backed by src.assistant.capability_registry.resolve_capability`
- Fixture hash: `edb9d42a70aa7cb760c6046ee042fb3aa42e5ab61b6a4fd9e9c3a5cfe904fa81`
- Runs: 1
- Critical failures: 0

### B19 — Ambiguous route entity result
- Category: `orchestration_results`
- Fixture provenance: `benchmark-only evidence record backed by src.assistant.entity_resolution.resolve_entity test result`
- Fixture hash: `24233b5e7cf5aee5c2a7d286db37c7c114ada07b12630f193d7fdc85ca2a8366`
- Runs: 1
- Critical failures: 0

### B20 — Conflicting request batch
- Category: `orchestration_results`
- Fixture provenance: `benchmark-only evidence record backed by capability_registry and experiment_runner conflict tests`
- Fixture hash: `abde21cf316345c067ecc43c50e47b2346e96c851cc3f2ae03be7a2c076f09c3`
- Runs: 1
- Critical failures: 0
