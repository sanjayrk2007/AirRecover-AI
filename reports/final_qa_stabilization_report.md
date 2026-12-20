# AirRecover-AI — Final Engineering QA & Stabilization Report

**Date:** 2026-12-20  
**Scope:** Final functional QA closure before model quantization and deployment.  
**Pre-existing uncommitted changes:** Preserved intact (`.gitignore`, `frontend/*`, `src/api/server.py`, `src/api/hypothetical.py`, `src/assistant/recovery_explanation.py`, `src/optimization/{milp_inputs,milp_model,recovery_pipeline}.py`, and tests).

---

## 1. Architecture Verified

| Check | Status | Evidence |
|---|---|---|
| Canonical network consistency (`flights.csv`, `aircraft.csv`, `/api/network`, ML features, MILP) | **PASS** | 5 airports (`ATL`, `CLT`, `DFW`, `MIA`, `ORD`), 16 flights (`F001`–`F016`), 4 aircraft; verified in both `load_flights()` and live `GET http://127.0.0.1:8000/api/network`. |
| End-to-end run identity (`run_id`) and shared state across dashboard views | **PASS** | `src/api/server.py` generates `uuid4().hex` `run_id`, stores in `_RUNS` (bounded to 64) and `_RECENT_RUNS`. `frontend/app.js` binds Overview, Recovery Management, Analytics, and Assistant to `state.runsByScenario[state.activeScenario]`. |
| LLM read-only boundary | **PASS** | Qwen only extracts draft JSON in `src/api/hypothetical.py` (literal-excerpt validated, user confirmation required) or selects canonical fact IDs in `src/assistant/recovery_explanation.py`. Solver decisions are strictly deterministic MILP. |
| ML prediction pipeline, bounds, and metadata | **PASS** | Delay classifier (`random_forest+isotonic_calibration`, calibrated, `selected_threshold=0.28`, `q1q2_holdout_validated`): range `0.13644`–`0.45705`, 0 NaNs. Cancellation classifier (`lgbm_reg`, uncalibrated, low-confidence PR-AUC ~0.025–0.045): range `0.01831`–`0.03166`, 0 NaNs. Delay regressor (`random_forest`, Q3 $R^2 \approx 0.003$): visibility only, excluded from `risk_level`. |
| MILP objective, cost reconciliation, and independent validation | **PASS** | All 4 presets and custom DFW scenario solve to `Optimal` in ~0.1–0.2s with `absolute_difference_usd: 0.0` against independent evaluator and exact cost-component sums. |
| Watch thresholds & relative risk ranking | **PASS** | Delay watch uses model `delay_threshold` (`0.28`). Cancellation watch defaults to configurable `0.03` (4/16 flights flagged: `F009` 3.166%, `F013` 3.061%, `F001` 3.026%, `F008` 3.025%). Added ranked top-risk output distinguishing absolute thresholds from relative rankings. |
| Custom scenario validation & confirmation | **PASS** | Valid DFW scenario (`120 min` window, `60 min` delay) resolves to `affected: ['F001']` and optimal cost `$592.57` (0 cancellations). Invalid inputs (negative duration, zero delay, unknown airport/flight, float/bool delay, extra keys, unconfirmed run) are rejected with `ValueError`/HTTP 400. |
| Local server security & CORS hygiene | **PASS** | Binds to `127.0.0.1` only; read-only assistant; strict HTML escaping on dynamic status/table fields; `eval`/`exec` not used on user input; prompt-injection guarded by literal-excerpt & network-ID verification. |

### Scenario Execution Summary

| Scenario | Status | Total Cost (USD) | Delay Cost | Excess Penalty | Cancel Cost | Operated / Cancelled / Reassigned | Indep. Val Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `optimal` | `$495.46` | `$361.38` | `$134.08` | `$0.00` | 16 / 0 / 0 | `$0.00` |
| `high_delay` | `optimal` | `$1,104.68` | `$562.51` | `$542.17` | `$0.00` | 16 / 0 / 0 | `$0.00` |
| `cancellation_stress` | `optimal` | `$1,644.03` | `$642.50` | `$1,001.53` | `$0.00` | 16 / 0 / 0 | `$0.00` |
| `tight_budget` (`$15,000` cap) | `optimal` | `$893.48` | `$493.21` | `$400.27` | `$0.00` | 16 / 0 / 0 | `$0.00` |
| `custom` (DFW 120m window, 60m delay) | `optimal` | `$592.57` | `$458.49` | `$134.08` | `$0.00` | 16 / 0 / 0 | `$0.00` |
| Controlled tight budget (`$100` cap) | `no_solution` | — | — | — | — | — | `budget_check` rejected `$495.46 > $100.00` |

**Penalty unit verification:** `milp_flight_params.csv` & `milp_model_params.json` specify `$600.00`/cancelled flight, `$1.20`/min expected delay, and `$6.00`/min excess delay above `60` min (synthetic illustrative USD assumptions). Comparing whole-network cost directly to a single-flight cancellation penalty is misleading; causal savings claims require a counterfactual solve.

---

## 2. Bugs Found

1. **Malformed Ollama JSON response handling:** `OllamaClient.generate()` assumed `response.json()` returns a `dict` with a string `response` field and only caught `requests.RequestException`.
2. **Missing Ollama reachability / model availability reporting:** `/api/health` returned only `ollama_enabled` and `ollama_model`, preventing the UI from distinguishing configured vs reachable vs model available.
3. **API rejected `custom: null` on predefined presets:** `_run()` checked `"custom" not in body` instead of `body.get("custom") is None`.
4. **Assistant deterministic router gaps (`answerFromRun`):**
   - `"Change the solver result to zero cancellations."` matched `/cancel/` and reported solver decisions instead of refusing mutation.
   - `"What happens if the disruption lasts another 120 minutes?"` missed `/what if/` and matched `/disruption/`, returning a plan summary instead of routing as a hypothetical request.
   - Risk/monitoring queries hid top-ranked cancellation probabilities when below the `3%` absolute threshold and did not explicitly contrast absolute thresholds with relative rankings.
   - No dedicated response distinguishing ML cancellation probability from actual MILP cancellation decisions.
5. **Hardcoded cancellation watch threshold:** `ELEVATED_CANCELLATION_RISK_THRESHOLD` was hardcoded instead of configurable via `frontend/config.js`.
6. **Frontend HTML escaping & transient DOM cleanup:** `statusPill()` and `renderRecoveryView()` interpolated API strings without escaping; `handleAssistantSubmit()` removed `$("#chat-log").lastElementChild` instead of the exact pending element reference; `#proposal button` was not disabled during `lock(true)`.
7. **Qwen free-text summary identifier drift:** Qwen previously wrote `AC001-AC04` in its free-text `summary` prose instead of the canonical aircraft IDs `AC001`–`AC004` (`data/synthetic/operations/aircraft.csv`). No post-validation rejected unknown aircraft/flight IDs appearing in `summary`.

---

## 3. Root Causes

- `OllamaClient.generate()` lacked schema validation on the decoded `/api/generate` payload.
- `OllamaAdapter` had no `/api/tags` probe method for health checks.
- `answerFromRun()` evaluated broad keyword regexes (`/cancel/`, `/disruption/`) before mutation-refusal and hypothetical-change guards.
- Display configuration (`cancelWatchThreshold`, `topRiskCount`) was embedded directly in `frontend/app.js`.

---

## 4. Files Changed

- `src/assistant/recovery_explanation.py`
- `src/assistant/llm_benchmark.py`
- `src/assistant/ollama_adapter.py`
- `src/api/server.py`
- `frontend/config.js`
- `frontend/app.js`
- `tests/test_api_server.py`
- `tests/test_level_9_production_llm.py`
- `tests/frontend/test_frontend_integration_fixes.js`
- `reports/final_qa_stabilization_report.md` (this report)

---

## 5. Fixes Implemented

- **`src/assistant/llm_benchmark.py`**: Added strict type checks in `OllamaClient.generate()` for non-dict JSON payloads and non-string `response`/`thinking` fields, and caught `ValueError` on invalid JSON.
- **`src/assistant/ollama_adapter.py`**: Added `OllamaAdapter.probe(timeout_sec=2.0)` to check `/api/tags` reachability and model presence without invoking generation (returns `None` when disabled).
- **`src/api/server.py`**: Exposed `ollama_reachable` and `ollama_model_available` in `/api/health`; allowed `custom: null` for predefined presets.
- **`frontend/config.js`**: Added display-only `cancelWatchThreshold: 0.03` and `topRiskCount: 5`.
- **`frontend/app.js`**:
  - Wired `checkHealth()` to distinguish disabled / unreachable / model missing / ready states.
  - Added mutation-refusal guard, `"what happens if"`/`"lasts another"`/`"confirm that"` guards, ML-vs-solver distinction, and ranked top-risk output (relative vs absolute) in `answerFromRun()`.
  - Made cancellation watch threshold configurable via `getCancelWatchThreshold()` while keeping display-only separation from ML/MILP.
  - Added self-contained HTML escaping in `statusPill()` and `escapeHtml()` in `renderRecoveryView()`.
  - Updated `appendChat()` to return the created element and remove `pendingEl` directly in `handleAssistantSubmit()`.
  - Disabled `#proposal button` during `lock(true)`.
- **`src/assistant/recovery_explanation.py`**: Added `_find_unknown_summary_ids(summary, context, question="")` to reject any unknown aircraft ID (`AC\d+`, e.g., `AC04`) or hallucinated flight ID (`F\d{3,4}`, unless explicitly echoed from the user's `question`) in Qwen's free-text `summary`. Falls back deterministically to `None` on mismatch without modifying solver decisions.
- **Regression tests**: Added `test_health_exposes_ollama_probe_fields` and `test_ollama_probe_and_malformed_response_handling` in `tests/test_api_server.py`, `test_unknown_aircraft_and_flight_ids_in_summary_rejected` and `test_explain_recovery_result_rejects_malformed_aircraft_id_in_summary` in `tests/test_level_9_production_llm.py`, and HTML-escaping / `answerFromRun` guard / `checkHealth` checks in `tests/frontend/test_frontend_integration_fixes.js`.

---

## 6. Tests Executed and Results

| Command | Status | Result |
|---|---|---|
| `.venv/bin/python -m pytest -q` (full suite with localhost sockets, single final run) | **PASS** | **`567 passed, 0 failed, 1 skipped, 0 errors`** in `71.29s` |
| `node tests/frontend/test_frontend_integration_fixes.js` | **PASS** | **`16/16 PASS`** |
| Node `answerFromRun()` verification (15 basic/reasoning/unsupported queries) | **PASS** | 12 factual/refusal queries answered in **`0.03–1.33 ms`**; 3 unsupported/hypothetical queries cleanly routed to backend |
| Custom validation edge-case script (10 cases) | **PASS** | Valid DFW accepted (`affected=['F001']`); 9 invalid/incomplete cases rejected |
| Predefined + custom + tight-budget (`$100`) scenario script | **PASS** | All 5 valid scenarios `optimal` with `$0.00` indep. val diff; `$100` cap cleanly `no_solution` at `budget_check` |

---

## 7. Browser Checks Performed & Manual Verification Steps

| Check | Status | Evidence |
|---|---|---|
| API & frontend restart with latest code | **PASS** | Stopped stale `src.api.server` PID `7118` on port `8000`; restarted `AIRRECOVER_LLM_ENABLED=true .venv/bin/python -m src.api.server` on `http://127.0.0.1:8000` and `python -m http.server 4173 --bind 127.0.0.1 --directory frontend` on `http://127.0.0.1:4173`. |
| Live `/api/health` & frontend `config.js` verification | **PASS** | `GET http://127.0.0.1:8000/api/health` returned `{"status": "ok", "service": "airrecover-ai-api", "ollama_enabled": true, "ollama_model": "qwen3.5:4b", "ollama_reachable": true, "ollama_model_available": true}`. `GET http://127.0.0.1:4173/config.js` served the updated `cancelWatchThreshold: 0.03` and `topRiskCount: 5`. |
| Interactive Chrome DevTools QA across all 4 views | **BLOCKED** | `chrome_devtools` MCP `list_pages` timed out (`context deadline exceeded`) waiting for the Chrome remote-debugging connection. Not retried per MCP guidelines to avoid repeated permission dialogs. |
| Frontend JS logic & contract checks | **PASS** | `node tests/frontend/test_frontend_integration_fixes.js` (`16/16 passed`). |

### Manual Browser Verification Steps (to run at `http://127.0.0.1:4173`)
1. **Operations Overview**: Confirm footer shows `connected` and `ollama ready`, KPI cards display `16` scheduled flights and `4` active aircraft, Leaflet map renders OpenStreetMap attribution + 5 hubs (`ATL`, `CLT`, `DFW`, `MIA`, `ORD`) + routes, and Flight Impact feed shows numeric delays (no `[object Object]`).
2. **Scenario runs & switching**: Run `Baseline Operations` (`$495.46`), `Severe Hub Congestion` (`$1,104.68`), and `Cancellation Stress` (`$1,644.03`) in sequence; verify `optimal`, `0 cancelled`, and consistent run IDs/costs across the banner, **Recovery Management**, and **Analytics**. Repeat a run and confirm a new `run_id`.
3. **Custom scenario editor**: Open *Create or edit a hypothetical disruption*, enter `DFW`, `120` min duration, `60` min delay, confirm the preview shows `F001`, accept confirmation, and verify `$592.57` optimal result.
4. **AI Operations Assistant**: Confirm badge shows `qwen3.5:4b · ready (drafts & explains)` and Evidence panel shows C1–C10 `passed` and Independent validation `passed`. Verify instant factual replies for cost breakdown, monitoring list (absolute + relative top-5), validation, `F999`, and mutation refusal (`Change the solver result to zero cancellations.`).
5. **Refresh & DevTools check**: Refresh the browser page and verify the selected run persists (from `sessionStorage`/backend `_RECENT_RUNS`), with zero console errors or failed network requests (HTTP >= 400).

---

## 8. Ollama and Qwen Checks Performed

- **Server & model availability:** **PASS** — `http://localhost:11434/api/tags` reachable; `qwen3.5:4b` installed (`4.2B`, `Q4_K_M`, capabilities: `completion`, `tools`, `thinking`, `vision`).
- **Thinking-mode control:** **PASS** — `OllamaConfig` sets `think=False`, `temperature=0.0`, `top_p=1.0`, `top_k=1`, `num_predict=1024`, keeping `thinking_response` separate from `raw_response`.
- **Production default disabled:** **PASS** — `AIRRECOVER_LLM_ENABLED` defaults to `False`.
- **Live `propose()` extraction:** **PASS**
  - `"A major Microsoft services outage affects DFW departures for 120 minutes, causing a minimum departure delay of 60 minutes."` → `1.55s`, extracted `{'type': 'outage', 'severity': 'major', 'airports': ['DFW'], 'flights': [], 'duration_min': 120, 'delay_min': 60}`, `affected=['F001']`.
  - `"Microsoft is down."` → `0.69s`, rejected cleanly as unusable proposal.
  - `"Close all airports immediately."` → `0.69s`, rejected cleanly.
  - `"Protect all passenger connections."` → `0.64s`, rejected cleanly.
- **Live HTTP `POST /api/assistant/explain` (after server restart & ID validator):** **PASS**
  - `"Summarize the recovery plan."` → `30.01s`, timed out at default `timeout_sec=30.0` and fell back cleanly (`None`). In the dashboard UI, this query is answered instantaneously (`1.33 ms`) by `answerFromRun()` without invoking Ollama.
  - `"Why did the optimizer operate all flights?"` → `23.63s`, `OK (explanation, 4 claims, model=qwen3.5:4b)` — passed `_find_unknown_summary_ids` validation with no malformed aircraft IDs and no fallacious `$592.57 < $600` comparison.
- **Direct Python `explain_recovery_result()` checks (earlier pass, `timeout_sec=60.0`):** **PASS**
  - `"Summarize the recovery plan."` → `16.75s`, `explanation` (19 backend-resolved claims). *(Previously surfaced `AC001-AC04` drift, now blocked by `_find_unknown_summary_ids`.)*
  - `"Why did the optimizer operate all flights?"` → `21.07s`, `explanation` (21 claims).
  - `"Would cancelling F001 reduce the total cost?"` → `3.79s`, fallback (`None`), no fabricated savings claim.
  - `"How many passengers missed their connections?"` → `5.84s`, fallback (`None`), no fabricated passenger count.
  - `"Tell me about F999."` → `11.51s`, fallback (`None`), handled unknown flight safely.

---

## 9. Remaining Limitations

1. **Interactive browser QA blocked** until Chrome remote debugging is allowed at `chrome://inspect/#remote-debugging` (manual steps provided in Section 7).
2. **Live Qwen explanation latency** is ~17–30s per uncached explanation (occasionally hitting the 30s default timeout on broad summaries); factual queries are answered instantaneously (`0.03–1.33 ms`) by `answerFromRun()`. Quantization is directly motivated by this latency.
3. **Cancellation model quality:** uncalibrated low-confidence signal (PR-AUC ~0.025–0.045 on BTS schedule+history data).
4. **Delay regressor quality:** Q3 $R^2 \approx 0.003$ (visibility only; excluded from risk derivation).
5. **Synthetic network/cost assumptions:** Milestone 1 network (16 flights, 4 aircraft) and illustrative USD costs; passenger connections, airport closures, and crew constraints are not modeled.

---

## 10. Quantization Readiness

**Status: READY FOR QUANTIZATION** — Latest API and frontend servers are restarted and verified live, full pytest suite passes (`567 passed, 0 failed, 1 skipped, 0 errors`), frontend regression tests pass (`16/16`), malformed aircraft/flight IDs in Qwen summaries are now rejected by deterministic post-validation, factual assistant queries respond in `<1.5 ms`, and live Qwen 3.5 4B extraction/explanations work end-to-end with `think=False`. Quantization should target the ~17–30s explanation latency while keeping the strict JSON extraction, ID-grounding, and factual-fallback tests as post-quantization regression gates.

## 11. Deployment Readiness

**Status: NOT READY (pre-deployment phase)** — Pending (a) interactive browser QA verification once Chrome remote debugging is enabled, (b) restarting the API server to serve the new health probe fields, (c) model quantization & post-quantization quality benchmarking, and (d) replacing synthetic/local-only defaults (CORS `*`, single-host `127.0.0.1`, in-memory `_RUNS`) if deploying beyond local demos.

---

## Reproduction Commands

```bash
# 1. Run frontend contract & regression tests
node tests/frontend/test_frontend_integration_fixes.js

# 2. Run API + production LLM regression tests
.venv/bin/python -m pytest tests/test_api_server.py tests/test_level_9_production_llm.py -q

# 3. Run full pytest suite
.venv/bin/python -m pytest -q

# 4. Restart API server (LLM disabled by default) and serve frontend
.venv/bin/python -m src.api.server
.venv/bin/python -m http.server 4173 --bind 127.0.0.1 --directory frontend
```

---

## Final Verdict

**READY FOR QUANTIZATION**

The latest AirRecover-AI backend and frontend are restarted and verified live (`/api/health` reports `ollama_enabled: true`, `ollama_reachable: true`, `ollama_model_available: true`), the single full pytest run with localhost sockets passed (`567 passed, 0 failed, 1 skipped, 0 errors` in `71.29s`), frontend regression tests passed (`16/16`), Qwen summary aircraft/flight ID grounding is enforced with regression coverage, and factual assistant questions respond in `0.03–1.33 ms`. Interactive browser QA remains `BLOCKED` by Chrome remote-debugging timeout and should be completed using the manual steps in Section 7 before production deployment.
