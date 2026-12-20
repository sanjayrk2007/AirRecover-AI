# AirRecover-AI Frontend

A static, dependency-free (no build step) operations console for the
AirRecover-AI backend (`src/api/server.py`). Open `index.html` directly or
serve the folder with any static file server.

## Running

1. Start the backend API (see repo root `README.md`):
   `python -m src.api.server` (defaults to `http://127.0.0.1:8000`).
2. Serve this folder, e.g. `python -m http.server 5173` from `frontend/`,
   then open `http://127.0.0.1:5173`.
3. If the API is hosted elsewhere, set `window.AIRRECOVER_API_BASE` before
   `config.js` loads (e.g. in a small inline script tag in `index.html`), or
   edit `config.js` directly.

## What talks to the backend

- `GET /api/health` — connection indicator in the left rail.
- `GET /api/network` — flight network map, KPIs, events feed.
- `GET /api/recovery/scenarios` — scenario picker, recent runs, comparison table.
- `POST /api/recovery/run` — "Run Recovery" button, assignments table, cost panel.
- `POST /api/assistant/explain` — AI Operations Assistant panel and evidence panel.

No operational data (flights, aircraft, predictions, costs, assignments,
explanations) is hardcoded or fabricated client-side. Where the backend has
not produced a result yet (no run for the selected scenario, no LLM
explanation available, no historical analytics endpoint), the UI shows an
explicit empty/error state rather than a placeholder number.

## Interactive recovery

### Hypothetical disruptions

Start the API with the repository dependencies, the checked-in models and
tests/fixtures/sample_or_demo_flights.csv present. CBC must be available to
PuLP COIN_CMD. The targeted checks used PuLP 4.3.1 with the cbc extra and
scikit-learn 1.9.1. Run from the repository root.

1. To enable local drafting and explanations, start Ollama with qwen3.5:4b
   available and launch `AIRRECOVER_LLM_ENABLED=1 python -m src.api.server`.
   Default is off. Manual editing works offline from Ollama.
2. Open Assistant → New hypothetical disruption. Describe the event and
   choose Draft with local assistant. POST /api/assistant/propose only
   extracts a draft. A major Microsoft outage alone leaves scope, duration
   and minimum delay unspecified. Supply missing fields and verify every
   value. Extraction is limited to literal codes and whole minutes.
3. For a reproducible example enter outage, major, DFW, 60 minutes and a
   minimum delay of 90 minutes. POST /api/recovery/preview checks the union
   of origins and explicit flights over a half-open UTC window starting
   at their first departure. Here only F001 qualifies. Each minute field
   accepts 1–1440. Review the exact list and confirm or dismiss. Only a
   POST /api/recovery/run with scenario_preset "custom", custom fields
   and boolean confirmed true executes it. Confirmation is a UI decision
   and API assertion, not authentication. Use on a trusted local machine.
4. Each floor enters the existing scenario generator before C10. For
   operated flights the larger of existing, scenario and custom delays
   applies. Overlapping scopes apply once. No external incident, IT system,
   airport capacity, passenger itinerary or connection protection is modeled.
   Severity and type are labels. Cancellation stress changes probability
   assumptions. The solver chooses cancellations. Budget is the existing
   post-solve acceptance check.
5. Overview shows unadjusted model risk (model delay threshold and
   3% cancellation watch for demo triage, independent of solver decisions). The frozen schedule supplies routes, UTC calendar,
   duration and approximate distance. Missing historical inputs use pooled
   numeric medians of the synthetic demo fixture. These are demonstration
   assumptions. Predictions cannot estimate causal effects of an outage.
   Preset multipliers apply only to the scenario generator, capped at 1.
6. Ask about the selected result, for example “What is the delay for F001?”
   POST /api/assistant/explain takes run_id and question. Only server-held
   results supply evidence. Include a flight ID for detailed delay facts.
   Questions guide validated fact selection. Arbitrary causal or counterfactual
   questions may have no supported answer. Invalid output, unavailable Ollama
   or ineligible results leave the deterministic evidence visible.

### State and verification

The local server shares latest completed results per preset (one custom slot)
and retains the last 64 IDs plus those latest results until restart. Each
execution gets its own ID and effective configuration. Refresh restores a
matching tab selection or identifies a replacement. Compare uses latest
snapshots. Trends include successful runs in this page lifetime only.
Transport failures clear the selected view. Refresh retrieves the last
server snapshot, which can predate a failed request.

Targeted regression commands from the repository root:

    python -m pytest -q tests/test_api_server.py tests/test_level_9_production_llm.py
    node tests/frontend/test_frontend_integration_fixes.js

A local Chromium smoke check covered dismissal, confirmed custom recovery,
reload, the cost chart, assignments and switching to an unrun preset with
local copies of Leaflet and Chart.js. Live map delivery, CDN availability
and real Qwen responses remain unverified. LLM tests use stubs.

The map risk controls also sort the flight list. The 3% review level is a
display heuristic for this synthetic network. Run questions about rankings,
flight details, costs and validation use recorded values directly. Other
questions go through the configured model and the existing evidence checks.
