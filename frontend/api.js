// Thin client for the AirRecover-AI backend (src/api/server.py).
// Every call hits a real endpoint; nothing here fabricates operational data.
// If an endpoint this UI needs does not exist yet on the backend, the
// relevant call below is clearly marked UNSUPPORTED and the UI surfaces
// that as a dependency gap rather than inventing a result.

const AirRecoverAPI = (() => {
  const BASE = window.AIRRECOVER_CONFIG.apiBase;

  async function request(path, options = {}) {
    const res = await fetch(`${BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    let body = null;
    try {
      body = await res.json();
    } catch (_) {
      // non-JSON or empty body
    }
    if (!res.ok) {
      const message = (body && body.error) || `${res.status} ${res.statusText}`;
      const err = new Error(message);
      err.status = res.status;
      err.body = body;
      throw err;
    }
    if (!body || typeof body !== "object") throw new Error("Invalid API response");
    return body;
  }

  return {
    // GET /api/health
    health: () => request("/api/health"),

    // GET /api/network
    network: () => request("/api/network"),

    // GET /api/recovery/scenarios -> { presets, recent_runs }
    scenarios: () => request("/api/recovery/scenarios"),

    // POST /api/recovery/run
    runRecovery: ({ scenarioPreset, budget, timeLimitSec, custom }) =>
      request("/api/recovery/run", {
        method: "POST",
        body: JSON.stringify({
          ...(custom ? {custom, confirmed: true} : {}),
          scenario_preset: scenarioPreset,
          budget: budget ?? null,
          time_limit_sec: timeLimitSec ?? 30,
        }),
      }),

    advice: (question, previous) => request("/api/assistant/advice", {
      method: "POST", body: JSON.stringify({question, previous}),
    }),
    propose: description => request("/api/assistant/propose", {
      method: "POST", body: JSON.stringify({description}),
    }),
    preview: custom => request("/api/recovery/preview", {
      method: "POST", body: JSON.stringify({custom}),
    }),

    // POST /api/assistant/explain
    explain: ({ runId, question }) =>
      request("/api/assistant/explain", {
        method: "POST",
        body: JSON.stringify({
          run_id: runId,
          question: question ?? null,
        }),
      }),

    // The backend does not currently expose a dedicated historical/analytics
    // time-series endpoint (only the live network snapshot and per-run
    // recovery results). Analytics trend charts are derived client-side from
    // whatever real recovery runs have been executed in this session, and
    // the UI labels this honestly instead of calling a non-existent endpoint.
    UNSUPPORTED_analyticsHistory: true,
  };
})();
