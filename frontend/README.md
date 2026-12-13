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

## Known backend dependency gaps

- **No analytics/history endpoint.** The backend only exposes the current
  network snapshot and per-run recovery results — there is no endpoint for
  historical delay/cancellation trends. The Analytics view's trend chart is
  built client-side from recovery runs executed during the current browser
  session (clearly labeled), not from persisted history. A
  `GET /api/analytics/history` (or similar) endpoint would let this show
  real historical trends instead. Adding it would require persisting
  recovery runs beyond the current in-process `_RECENT_RUNS` cache (which
  is cleared on every server restart and keyed only by scenario preset, so
  it cannot hold a time-ordered run history) -- e.g. a run log file or
  database and a storage-format decision, which is a separate concern from
  the backend/frontend integration fix this covers. Analytics therefore
  remains intentionally session-scoped for now; this is a documented
  limitation, not an oversight.
- **`/api/assistant/explain` does not accept a question.** The endpoint
  (and `explain_recovery_result`) always explains the full latest recovery
  result; it has no parameter for targeted natural-language Q&A yet, even
  though the request body already includes a `question` field for forward
  compatibility. The assistant panel sends the user's question but
  surfaces this limitation explicitly rather than faking a targeted answer.
- **LLM explanations are opportunistic.** `explain_recovery_result` returns
  `None` when Ollama is disabled, the pipeline status is ineligible, or
  validation fails. The UI treats `None` as a normal fallback state (shown
  via the evidence panel and a system note), not an error.
