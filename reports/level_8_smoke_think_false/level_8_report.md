# Level 8 LLM Benchmark Report

This report is for the benchmark-only harness. It does not modify production recovery decisions.

## Metadata

- Model: `qwen3.5:4b`
- Ollama: `{'version': '0.30.11'}`
- Runtime: `macOS-26.4-arm64-arm-64bit-Mach-O`
- Configuration: `{"num_ctx": 8192, "num_predict": 1024, "primary_configuration": false, "repetitions": 1, "seed": null, "seed_supplied": false, "temperature": 0.2, "think": false, "top_k": 40, "top_p": 0.9}`

## Aggregate

- Total runs: 1
- Critical failures: 0
- Human review pending: 0
- JSON parse success: 1.0
- Semantic validation success: 0.0

## Category Results

- `recovery_decisions`: weighted mean 25.0, 0 critical failures

## Case Results

### B01 — Verified optimal recovery run
- Category: `recovery_decisions`
- Fixture provenance: `real pipeline execution with the flat ML prediction fixture`
- Fixture hash: `e910e2ac6b4c9b23349ab54e8444f77328f2424a7dbf08838f3e5a38c8a7ac75`
- Runs: 1
- Critical failures: 0
