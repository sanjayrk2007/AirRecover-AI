# Level 9: Production LLM Integration (Qwen3.5-4B / Ollama)

## Overview
Level 9 integrates Qwen3.5-4B (served via Ollama) as an optional, read-only explanation layer on top of `run_recovery_pipeline()` and `build_recovery_context()`. It reuses Level 8's deterministic fact catalog, response assembly, and strict validation without modifying ML prediction or MILP optimization logic.

## Architecture
1. **Ollama Adapter** (`src/assistant/ollama_adapter.py`):
   - `OllamaConfig`: Frozen configuration dataclass. Disabled by default (`enabled=False`).
   - `OllamaAdapter`: Wraps `OllamaClient` from `src.assistant.llm_benchmark` and catches transport/timeout/HTTP errors, returning `OllamaInvocation` with `error` set.
2. **Explanation Service** (`src/assistant/recovery_explanation.py`):
   - `explain_recovery_result(pipeline_result, *, config=None, adapter=None, baseline_snapshot=None) -> dict | None`
   - `attach_llm_explanation(pipeline_result, ...) -> dict` (returns a shallow copy with `llm_explanation` populated).

## Configuration
Production LLM invocation is **disabled by default**. To enable it explicitly, either pass `OllamaConfig(enabled=True)` or set environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `AIRRECOVER_LLM_ENABLED` | `false` | Set to `true` / `1` / `yes` to enable LLM explanations |
| `AIRRECOVER_OLLAMA_MODEL` | `qwen3.5:4b` | Ollama model tag |
| `AIRRECOVER_OLLAMA_ENDPOINT` | `http://localhost:11434` | Ollama base URL |
| `AIRRECOVER_OLLAMA_TIMEOUT_SEC` | `30.0` | HTTP request timeout in seconds |

## API Contract
- **Input**: `pipeline_result` dict from `src.optimization.recovery_pipeline.run_recovery_pipeline()`.
- **Output (`llm_explanation`)**:
  - `None` when disabled, ineligible, or on any failure (timeout, Ollama unavailable, invalid JSON, invalid fact selection, or semantic/validation failure).
  - On success, a validated dict:
    ```json
    {
      "status": "explanation",
      "summary": "...",
      "claims": [...],
      "limitations": [...],
      "unsupported_requests": [...],
      "model": "qwen3.5:4b",
      "latency_sec": 0.42
    }
    ```

## Safety Boundaries
1. **Post-Recovery Only**: Invoked only when `status in {"optimal", "feasible_not_proven_optimal"}`, `recovery_decisions` is present, and `build_recovery_context()` sets `explanation_eligibility["decision_explanations_allowed"] is True`.
2. **Read-Only / No Solver Mutation**: `attach_llm_explanation` returns a shallow copy and never modifies `recovery_decisions`, `ml_predictions`, `solver_diagnostics`, `independent_validation`, or `status`.
3. **Strict Level 8 Validation**: Every response passes `assemble_selected_response()` and `validate_response()` before being returned.
4. **Deterministic Fallback**: Any failure returns `llm_explanation: None`.
