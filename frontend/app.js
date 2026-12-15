// AirRecover-AI Operations Console
// All operational data (network, predictions, recovery decisions, solver
// diagnostics, LLM explanations) comes from the backend API only. This file
// renders what the backend returns; it never invents flight, cost, or
// decision data. Where the backend has no data for a view, that view shows
// an explicit empty/error/fallback state instead.

(function () {
  // "Elevated cancellation risk" threshold used for the KPI tile, the event
  // feed, and map coloring. This used to be hardcoded as `>= 0.3` in each of
  // those places, but server.py's _build_predictions_for_preset() only ever
  // produces cancellation_probability up to ~0.2 (base_cancel in
  // [0.01, 0.08] * the worst preset's cancel_scale of 2.5 = 0.2), so `0.3`
  // could never fire and this KPI/feed/map signal was permanently inert.
  // scenario_framework.py's own DEFAULT_CANCELLATION_THRESHOLD is 0.05.
  // Actual per-preset ceilings (seed=42): baseline 0.078, high_delay 0.094,
  // tight_budget 0.117, cancellation_stress 0.195. 0.10 sits strictly
  // between high_delay's ceiling and tight_budget's, so it stays silent for
  // baseline/high_delay while actually firing for cancellation_stress AND
  // tight_budget (0.12, tried earlier, missed tight_budget's 0.117 ceiling).
  const ELEVATED_CANCELLATION_RISK_THRESHOLD = 0.10;

  const state = {
    network: null,
    scenarios: [],
    activeScenario: "baseline",
    runsByScenario: {}, // scenario_preset -> { pipeline_result, recovery_context }
    runHistory: [], // ordered list of {scenario, timestamp, pipeline_result} this session, for analytics trend
    mapLayer: "all",
    map: null,
    mapMarkers: [],
    charts: {},
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  // ---------------------------------------------------------------- nav ----
  function initNav() {
    $$(".rail-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        $$(".rail-tab").forEach((t) => t.classList.remove("is-active"));
        tab.classList.add("is-active");
        const view = tab.dataset.view;
        $$(".view").forEach((v) => v.classList.remove("is-active"));
        $(`#view-${view}`).classList.add("is-active");
        const titles = {
          overview: ["Operations Overview", "Live network state · ML risk · recovery posture"],
          recovery: ["Recovery Management", "Solver-validated aircraft reassignment and cancellation decisions"],
          analytics: ["Analytics", "Trends derived from recovery runs executed this session"],
          assistant: ["AI Operations Assistant", "Explains validated backend results — cannot alter solver decisions"],
        };
        $("#view-title").textContent = titles[view][0];
        $("#view-sub").textContent = titles[view][1];
        if (view === "overview" && state.map) {
          setTimeout(() => state.map.invalidateSize(), 50);
        }
        if (view === "analytics") renderAnalytics();
      });
    });
  }

  // --------------------------------------------------------- connection ----
  async function checkHealth() {
    const dot = $("#conn-dot");
    const label = $("#conn-label");
    const sub = $("#conn-sub");
    try {
      const h = await AirRecoverAPI.health();
      dot.className = "dot ok";
      label.textContent = "connected";
      sub.textContent = `${window.AIRRECOVER_CONFIG.apiBase} · ollama ${h.ollama_enabled ? "on" : "off"}`;
      // Previously hardcoded as "Qwen3.5-4B" in index.html, never reflecting
      // the backend's actual configured ollama_model (AIRRECOVER_OLLAMA_MODEL
      // from /api/health) -- misleading the instant a different model is
      // configured. Render the real model name, and say plainly when the
      // service is off instead of naming a model that isn't running.
      const modelBadge = $("#assistant-model-badge");
      if (modelBadge) {
        modelBadge.textContent = h.ollama_enabled
          ? `${h.ollama_model} · explains validated results only`
          : "explains validated results only (ollama disabled)";
      }
    } catch (e) {
      dot.className = "dot bad";
      label.textContent = "unreachable";
      sub.textContent = window.AIRRECOVER_CONFIG.apiBase;
    }
  }

  // -------------------------------------------------------------- utils ----
  function fmtUsd(n) {
    if (n === null || n === undefined || Number.isNaN(n)) return "—";
    return "$" + Number(n).toLocaleString(undefined, { maximumFractionDigits: 0 });
  }
  function fmtPct(n) {
    if (n === null || n === undefined) return "—";
    return (n * 100).toFixed(1) + "%";
  }
  function available(section) {
    return section && section.available === true;
  }

  // ------------------------------------------------------------ network ----
  async function loadNetwork() {
    try {
      state.network = await AirRecoverAPI.network();
      renderKpis();
      renderMap();
      renderFeed();
    } catch (e) {
      $("#kpi-row").innerHTML = `<p class="error-note">Could not load network data: ${e.message}</p>`;
      $("#map").innerHTML = `<p class="error-note" style="padding:16px;">Flight network unavailable — ${e.message}</p>`;
    }
  }

  function renderKpis() {
    const net = state.network;
    if (!net) return;
    const row = $("#kpi-row");
    const preds = latestPredictionsLookup();
    let delayed = 0, atRiskCancel = 0;
    if (preds) {
      Object.values(preds).forEach((p) => {
        if (p.delay_probability >= 0.5) delayed += 1;
        if (p.cancellation_probability >= ELEVATED_CANCELLATION_RISK_THRESHOLD) atRiskCancel += 1;
      });
    }
    row.innerHTML = `
      <div class="kpi"><div class="kpi-label">Scheduled flights</div><div class="kpi-value">${net.summary.total_flights}</div></div>
      <div class="kpi"><div class="kpi-label">Active aircraft</div><div class="kpi-value">${net.summary.total_aircraft}</div></div>
      <div class="kpi"><div class="kpi-label">Elevated delay risk</div><div class="kpi-value ${delayed ? "warn" : "ok"}">${preds ? delayed : "—"}</div></div>
      <div class="kpi"><div class="kpi-label">Elevated cancellation risk</div><div class="kpi-value ${atRiskCancel ? "crit" : "ok"}">${preds ? atRiskCancel : "—"}</div></div>
    `;
  }

  function latestPredictionsLookup() {
    const run = state.runsByScenario[state.activeScenario];
    const ml = run?.pipeline_result?.ml_predictions;
    if (!ml || !ml.predictions) return null;
    const map = {};
    ml.predictions.forEach((p) => (map[p.flight_id] = p));
    return map;
  }

  function renderFeed() {
    const net = state.network;
    const feed = $("#events-feed");
    if (!net) return;
    const preds = latestPredictionsLookup();
    const flights = net.flights.slice(0, 40);
    const items = flights.map((f) => {
      const p = preds ? preds[String(f.flight_id)] : null;
      let sev = "ok", text = `${f.flight_id} ${f.origin} → ${f.destination} scheduled on time.`;
      if (p && p.cancellation_probability >= ELEVATED_CANCELLATION_RISK_THRESHOLD) {
        sev = "crit";
        text = `${f.flight_id} ${f.origin} → ${f.destination}: elevated cancellation risk (${fmtPct(p.cancellation_probability)}).`;
      } else if (p && p.delay_probability >= 0.5) {
        sev = "warn";
        text = `${f.flight_id} ${f.origin} → ${f.destination}: elevated delay risk (${fmtPct(p.delay_probability)}).`;
      }
      return { sev, text };
    });
    const ranked = items.filter((i) => i.sev !== "ok").concat(items.filter((i) => i.sev === "ok")).slice(0, 18);
    feed.innerHTML = ranked
      .map(
        (i) => `<li class="feed-item"><span class="feed-dot sw-${i.sev}"></span>
          <div><div class="feed-text">${i.text}</div></div></li>`
      )
      .join("") || `<p class="empty-note">No flight events available.</p>`;
  }

  // ------------------------------------------------------------- map ------
  function initMap() {
    state.map = L.map("map", { zoomControl: true, attributionControl: true }).setView([39.5, -98.35], 4);
    // CARTO's dark_all basemap tiles now require an API key and return
    // "API KEY REQUIRED" instead of imagery. Use the standard OpenStreetMap
    // tile service, which stays free and keyless, and apply a CSS filter
    // (see .map-canvas .leaflet-tile-pane in styles.css) to match the
    // console's dark theme. Leaflet's pan/zoom/marker/tooltip behavior is
    // unaffected — only the tile source and attribution changed.
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors",
    }).addTo(state.map);
  }

  function renderMap() {
    if (!state.map) return;
    const net = state.network;
    if (!net) return;
    state.mapMarkers.forEach((m) => state.map.removeLayer(m));
    state.mapMarkers = [];

    const airportByCode = {};
    net.airports.forEach((a) => (airportByCode[a.code] = a));
    net.airports.forEach((a) => {
      const marker = L.circleMarker([a.lat, a.lon], {
        radius: 5, color: "#4FD1E8", fillColor: "#4FD1E8", fillOpacity: 0.9, weight: 1,
      }).bindTooltip(`${a.code} — ${a.name}`);
      marker.addTo(state.map);
      state.mapMarkers.push(marker);
    });

    const preds = latestPredictionsLookup();
    const layer = state.mapLayer;
    net.flights.slice(0, 250).forEach((f) => {
      const o = airportByCode[f.origin], d = airportByCode[f.destination];
      if (!o || !d) return;
      const p = preds ? preds[String(f.flight_id)] : null;
      let color = "#3DDC97", weight = 1, opacity = 0.35;
      if (p) {
        if (layer === "cancel") {
          color = p.cancellation_probability >= ELEVATED_CANCELLATION_RISK_THRESHOLD ? "#E8544B" : "#232B52";
          opacity = p.cancellation_probability >= ELEVATED_CANCELLATION_RISK_THRESHOLD ? 0.85 : 0.12;
        } else if (layer === "delay") {
          color = p.delay_probability >= 0.5 ? "#F2A33C" : "#232B52";
          opacity = p.delay_probability >= 0.5 ? 0.85 : 0.12;
        } else {
          if (p.cancellation_probability >= ELEVATED_CANCELLATION_RISK_THRESHOLD) { color = "#E8544B"; opacity = 0.7; }
          else if (p.delay_probability >= 0.5) { color = "#F2A33C"; opacity = 0.6; }
        }
      }
      const line = L.polyline([[o.lat, o.lon], [d.lat, d.lon]], { color, weight, opacity }).bindTooltip(
        `${f.flight_id}: ${f.origin} → ${f.destination}`
      );
      line.addTo(state.map);
      state.mapMarkers.push(line);
    });
  }

  function initLayerControls() {
    $$("#layer-controls .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $$("#layer-controls .chip").forEach((c) => c.classList.remove("is-active"));
        chip.classList.add("is-active");
        state.mapLayer = chip.dataset.layer;
        renderMap();
      });
    });
  }

  // --------------------------------------------------------- scenarios ----
  async function loadScenarios() {
    const select = $("#scenario-select");
    try {
      const data = await AirRecoverAPI.scenarios();
      state.scenarios = data.presets || [];
      select.innerHTML = state.scenarios
        .map((p) => `<option value="${p.id}">${p.label}</option>`)
        .join("");
      select.value = state.activeScenario;
      (data.recent_runs || []).forEach((run) => {
        if (run && run.scenario_preset) state.runsByScenario[run.scenario_preset] = run;
      });
      renderRecoveryView();
      renderCompareTable();
    } catch (e) {
      select.innerHTML = `<option>unavailable</option>`;
    }
  }

  function initScenarioPicker() {
    $("#scenario-select").addEventListener("change", (e) => {
      state.activeScenario = e.target.value;
      renderKpis();
      renderMap();
      renderFeed();
      renderRecoveryView();
    });
  }

  // ---------------------------------------------------------- recovery ----
  async function runRecovery() {
    const btn = $("#run-recovery-btn");
    btn.disabled = true;
    btn.textContent = "Running…";
    $("#solver-row").innerHTML = `<p class="loading-note">Solving recovery optimization…</p>`;
    try {
      const result = await AirRecoverAPI.runRecovery({ scenarioPreset: state.activeScenario });
      state.runsByScenario[state.activeScenario] = result;
      state.runHistory.push({
        scenario: state.activeScenario,
        timestamp: new Date().toISOString(),
        pipeline_result: result.pipeline_result,
      });
      renderKpis();
      renderMap();
      renderFeed();
      renderRecoveryView();
      renderCompareTable();
    } catch (e) {
      $("#solver-row").innerHTML = `<p class="error-note">Recovery run failed: ${e.message}</p>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Recovery";
    }
  }

  function statusPill(status) {
    const s = String(status || "").toLowerCase();
    if (s.includes("optimal") || s === "success" || s === "passed") return `<span class="status-pill status-ok">${status}</span>`;
    if (s.includes("infeasible") || s.includes("fail") || s.includes("error")) return `<span class="status-pill status-crit">${status}</span>`;
    return `<span class="status-pill status-warn">${status}</span>`;
  }

  // True schema: ctx.validation_metadata.independent_objective_validation.status
  // (src/assistant/recovery_context.py), one of "passed" | "failed" |
  // "skipped" | "not_reported" | "not_performed". The frontend previously
  // read a nonexistent ctx.diagnostics.independent_validation.value.passed
  // path, so this always rendered "not available". This reads the real
  // field and renders the status the backend reports -- it never derives
  // validation success from the solver's own optimal/feasible status: a solver status
  // of "optimal" says nothing about whether the independent USD objective
  // cross-check actually passed.
  function renderIndependentValidationStatus(ctx) {
    const status = ctx?.validation_metadata?.independent_objective_validation?.status;
    if (!status) return "not available";
    return statusPill(status);
  }

  function renderRecoveryView() {
    const run = state.runsByScenario[state.activeScenario];
    const solverRow = $("#solver-row");
    const tbody = $("#assignments-table tbody");
    const metricsBox = $("#recovery-metrics");

    if (!run || !run.pipeline_result) {
      solverRow.innerHTML = `<p class="empty-note">No recovery run yet for this scenario. Select &ldquo;Run Recovery&rdquo; above.</p>`;
      tbody.innerHTML = `<tr><td colspan="6" class="empty-note">No assignments to display.</td></tr>`;
      metricsBox.innerHTML = `<p class="empty-note">Run the recovery solver to see cost and delay impact.</p>`;
      return;
    }

    const pr = run.pipeline_result;
    const ctx = run.recovery_context;
    const diag = pr.solver_diagnostics || {};
    solverRow.innerHTML = `
      <div class="solver-stat"><span class="k">Pipeline status</span><span class="v">${statusPill(pr.status)}</span></div>
      <div class="solver-stat"><span class="k">Solver status</span><span class="v">${diag.solver_status ?? "—"}</span></div>
      <div class="solver-stat"><span class="k">Has solution</span><span class="v">${diag.has_solution === undefined ? "—" : diag.has_solution}</span></div>
      <div class="solver-stat"><span class="k">Solve time</span><span class="v">${diag.solve_time_sec !== undefined ? diag.solve_time_sec.toFixed(2) + "s" : "—"}</span></div>
      <div class="solver-stat"><span class="k">Independent validation</span><span class="v">${
        renderIndependentValidationStatus(ctx)
      }</span></div>
    `;

    const decisions = pr.recovery_decisions;
    if (!decisions) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-note">Solver produced no recovery plan for this scenario (status: ${pr.status}).</td></tr>`;
      metricsBox.innerHTML = `<p class="empty-note">No cost breakdown — the solver did not reach a feasible plan.</p>`;
      return;
    }

    const flightsByID = {};
    (state.network?.flights || []).forEach((f) => (flightsByID[String(f.flight_id)] = f));
    const delaysByFlight = decisions.delays_by_flight_by_scenario || {};
    const scenarioWeights = pr.scenario_assumptions?.scenario_weights;

    tbody.innerHTML = (decisions.aircraft_assignments || [])
      .map((a) => {
        const f = flightsByID[String(a.flight_id)] || {};
        const cancelled = decisions.cancellations?.includes(a.flight_id);
        const delayVal = firstDelayValue(delaysByFlight[a.flight_id], scenarioWeights);
        const status = cancelled ? "Cancelled" : a.reassigned ? "Reassigned" : "As scheduled";
        const pillClass = cancelled ? "status-crit" : a.reassigned ? "status-warn" : "status-ok";
        return `<tr>
          <td>${a.flight_id}</td>
          <td>${f.origin ?? "—"}</td>
          <td>${f.destination ?? "—"}</td>
          <td>${a.assigned_aircraft ?? "—"}${a.reassigned ? ` <span style="color:var(--muted-dim)">(was ${a.original_aircraft})</span>` : ""}</td>
          <td><span class="status-pill ${pillClass}">${status}</span></td>
          <td>${delayVal ?? (cancelled ? "—" : "0")}</td>
        </tr>`;
      })
      .join("");

    const cb = decisions.cost_breakdown_usd || {};
    metricsBox.innerHTML = `
      <div class="metric-row"><span class="metric-label">Total objective</span><span class="metric-value">${fmtUsd(cb.total_objective)}</span></div>
      <div class="metric-row"><span class="metric-label">Cancellation cost</span><span class="metric-value">${fmtUsd(cb.cancellation_cost)}</span></div>
      <div class="metric-row"><span class="metric-label">Expected delay cost</span><span class="metric-value">${fmtUsd(cb.expected_delay_cost)}</span></div>
      <div class="metric-row"><span class="metric-label">Expected excess penalty</span><span class="metric-value">${fmtUsd(cb.expected_excess_penalty)}</span></div>
      <div class="metric-row"><span class="metric-label">Operated / cancelled flights</span><span class="metric-value">${decisions.operated_flights ?? "—"} / ${decisions.cancelled_flights ?? (decisions.cancellations || []).length}</span></div>
      <div class="metric-row"><span class="metric-label">Reassignments</span><span class="metric-value">${(decisions.reassignments || []).length}</span></div>
    `;
  }

  function firstDelayValue(byScenario, scenarioWeights) {
    // byScenario: { [scenarioName]: { delay_min, excess_delay_min } }
    // (src/optimization/recovery_pipeline.py:_recovery_decisions_section).
    // Each scenario entry is an object, not a bare number — pull out
    // delay_min explicitly instead of rendering the object itself.
    //
    // Reading a single scenario by object-insertion order (`Object.values(...)[0]`)
    // always picked the "nominal" key (scenario_framework.py's
    // build_network_scenarios fixes dict insertion order to nominal first),
    // which is just the raw frozen initial_delay_minutes from flights.csv --
    // the same value regardless of which scenario preset was run. Instead,
    // compute the probability-weighted expected delay across every retained
    // scenario (Σ weight × delay_min), using
    // pipeline_result.scenario_assumptions.scenario_weights (scenarioWeights
    // here). If weights aren't available, fall back to a plain average
    // across the available scenario entries -- still never just "the first
    // one" -- so this degrades gracefully instead of breaking.
    if (!byScenario) return null;
    const entries = Object.entries(byScenario);
    if (!entries.length) return null;

    const delayFor = (v) => {
      if (typeof v === "number") return v;
      if (v && typeof v === "object" && typeof v.delay_min === "number") return v.delay_min;
      return null;
    };

    if (scenarioWeights && Object.keys(scenarioWeights).length) {
      let weightedSum = 0;
      let weightTotal = 0;
      entries.forEach(([omega, v]) => {
        const w = scenarioWeights[omega];
        const delay = delayFor(v);
        if (typeof w === "number" && typeof delay === "number") {
          weightedSum += w * delay;
          weightTotal += w;
        }
      });
      if (weightTotal > 0) return Math.round(weightedSum / weightTotal);
    }

    const delays = entries.map(([, v]) => delayFor(v)).filter((v) => typeof v === "number");
    if (!delays.length) return null;
    return Math.round(delays.reduce((a, b) => a + b, 0) / delays.length);
  }

  function renderCompareTable() {
    const tbody = $("#compare-table tbody");
    const rows = Object.entries(state.runsByScenario);
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-note">Run recovery for one or more scenarios to compare them here.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map(([presetId, run]) => {
        const preset = state.scenarios.find((p) => p.id === presetId);
        const decisions = run.pipeline_result?.recovery_decisions;
        const cb = decisions?.cost_breakdown_usd;
        const delays = decisions?.delays_by_flight_by_scenario || {};
        const scenarioWeights = run.pipeline_result?.scenario_assumptions?.scenario_weights;
        const avgDelay = averageDelay(delays, scenarioWeights);
        return `<tr>
          <td>${preset ? preset.label : presetId}</td>
          <td>${statusPill(run.pipeline_result?.status)}</td>
          <td>${cb ? fmtUsd(cb.total_objective) : "—"}</td>
          <td>${decisions ? (decisions.cancellations || []).length : "—"}</td>
          <td>${decisions ? (decisions.reassignments || []).length : "—"}</td>
          <td>${avgDelay !== null ? avgDelay.toFixed(1) + " min" : "—"}</td>
        </tr>`;
      })
      .join("");
  }

  function averageDelay(delaysByFlight, scenarioWeights) {
    const vals = [];
    Object.values(delaysByFlight).forEach((byScenario) => {
      const v = firstDelayValue(byScenario, scenarioWeights);
      if (typeof v === "number") vals.push(v);
    });
    if (!vals.length) return null;
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  }

  // --------------------------------------------------------- analytics ----
  function destroyChart(key) {
    if (state.charts[key]) { state.charts[key].destroy(); delete state.charts[key]; }
  }

  function showCanvas(canvasId) {
    const canvas = $(`#${canvasId}`);
    canvas.style.display = "block";
    canvas.parentElement.querySelector(".chart-empty-note")?.remove();
  }

  function chartTheme() {
    return {
      color: "#8A92B8",
      grid: "#1B2240",
    };
  }

  function renderAnalytics() {
    const theme = chartTheme();
    const history = state.runHistory;

    // Trend: total objective & cancellations across runs executed this session, in order run.
    destroyChart("trend");
    const trendLabels = history.map((h, i) => `Run ${i + 1} · ${h.scenario}`);
    const cancelSeries = history.map((h) => (h.pipeline_result?.recovery_decisions?.cancellations || []).length);
    const delaySeries = history.map((h) => {
      const avg = averageDelay(
        h.pipeline_result?.recovery_decisions?.delays_by_flight_by_scenario || {},
        h.pipeline_result?.scenario_assumptions?.scenario_weights
      );
      return avg === null ? 0 : Math.round(avg);
    });
    if (history.length) {
      showCanvas("chart-trend");
      state.charts.trend = new Chart($("#chart-trend"), {
        type: "line",
        data: {
          labels: trendLabels,
          datasets: [
            { label: "Cancellations", data: cancelSeries, borderColor: "#E8544B", backgroundColor: "#E8544B", tension: 0.25 },
            { label: "Avg delay (min)", data: delaySeries, borderColor: "#F2A33C", backgroundColor: "#F2A33C", tension: 0.25 },
          ],
        },
        options: chartOpts(theme),
      });
    } else {
      emptyCanvasNote("chart-trend", "No recovery runs executed yet this session — run recovery scenarios to populate trend data.");
    }

    // Aircraft utilization and cost breakdown below both reflect the ACTIVE
    // scenario's run (state.activeScenario) -- the same run Recovery
    // Management shows -- not simply the most-recently-inserted run in
    // state.runsByScenario (object key insertion order), which could be a
    // different scenario than the one currently selected and would make
    // Analytics and Recovery Management disagree on cost for what looks
    // like "the current scenario".
    destroyChart("util");
    const latestRun = state.runsByScenario[state.activeScenario];
    const assignments = latestRun?.pipeline_result?.recovery_decisions?.aircraft_assignments;
    if (assignments && state.network?.aircraft) {
      showCanvas("chart-util");
      const flightsPerTail = {};
      assignments.forEach((a) => {
        if (!a.assigned_aircraft) return;
        flightsPerTail[a.assigned_aircraft] = (flightsPerTail[a.assigned_aircraft] || 0) + 1;
      });
      const totalTails = state.network.aircraft.length;
      const usedTails = Object.keys(flightsPerTail).length;
      state.charts.util = new Chart($("#chart-util"), {
        type: "doughnut",
        data: {
          labels: ["Utilized tails", "Idle tails"],
          datasets: [{ data: [usedTails, Math.max(totalTails - usedTails, 0)], backgroundColor: ["#4FD1E8", "#232B52"] }],
        },
        options: { plugins: { legend: { labels: { color: theme.color } } } },
      });
    } else {
      emptyCanvasNote("chart-util", "Run a recovery scenario to compute aircraft utilization from real assignments.");
    }

    // Cost breakdown: latest run's cost components.
    destroyChart("cost");
    const cb = latestRun?.pipeline_result?.recovery_decisions?.cost_breakdown_usd;
    if (cb) {
      showCanvas("chart-cost");
      state.charts.cost = new Chart($("#chart-cost"), {
        type: "bar",
        data: {
          labels: ["Cancellation", "Expected delay", "Excess penalty"],
          datasets: [{ label: "Cost (USD)", data: [cb.cancellation_cost, cb.expected_delay_cost, cb.expected_excess_penalty], backgroundColor: ["#E8544B", "#F2A33C", "#8A92B8"] }],
        },
        options: chartOpts(theme, true),
      });
    } else {
      emptyCanvasNote("chart-cost", "No cost breakdown available — run a recovery scenario first.");
    }

    // Operational performance metrics
    const perf = $("#perf-metrics");
    if (latestRun) {
      const d = latestRun.pipeline_result.recovery_decisions;
      const diag = latestRun.pipeline_result.solver_diagnostics || {};
      perf.innerHTML = `
        <div class="metric-row"><span class="metric-label">Operated flights</span><span class="metric-value">${d?.operated_flights ?? "—"}</span></div>
        <div class="metric-row"><span class="metric-label">Cancelled flights</span><span class="metric-value">${(d?.cancellations || []).length}</span></div>
        <div class="metric-row"><span class="metric-label">Reassignment rate</span><span class="metric-value">${d ? fmtPct((d.reassignments || []).length / Math.max(d.operated_flights || 1, 1)) : "—"}</span></div>
        <div class="metric-row"><span class="metric-label">Solver objective</span><span class="metric-value">${diag.objective_usd !== undefined ? fmtUsd(diag.objective_usd) : "—"}</span></div>
        <div class="metric-row"><span class="metric-label">Solve time</span><span class="metric-value">${diag.solve_time_sec !== undefined ? diag.solve_time_sec.toFixed(2) + "s" : "—"}</span></div>
      `;
    } else {
      perf.innerHTML = `<p class="empty-note">Run a recovery scenario to populate operational performance metrics.</p>`;
    }
  }

  function chartOpts(theme, stacked) {
    return {
      scales: {
        x: { ticks: { color: theme.color }, grid: { color: theme.grid } },
        y: { ticks: { color: theme.color }, grid: { color: theme.grid } },
      },
      plugins: { legend: { labels: { color: theme.color } } },
    };
  }

  function emptyCanvasNote(canvasId, text) {
    const canvas = $(`#${canvasId}`);
    const parent = canvas.parentElement;
    let note = parent.querySelector(".chart-empty-note");
    if (!note) {
      note = document.createElement("p");
      note.className = "empty-note chart-empty-note";
      parent.appendChild(note);
    }
    note.textContent = text;
    canvas.style.display = "none";
    note.style.display = "block";
  }

  // --------------------------------------------------------- assistant ----
  function appendChat(role, html) {
    const log = $("#chat-log");
    const div = document.createElement("div");
    div.className = `chat-msg chat-${role}`;
    div.innerHTML = html;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
  }

  // Real recovery-context schema (src/assistant/recovery_context.py):
  // top-level fields validation_metadata, objective_value_and_cost_breakdown_usd,
  // cancellation_decisions, ml_predictions_and_confidence -- the context
  // has no diagnostics/decisions/predictions sub-namespace. Reading those
  // nonexistent paths meant this panel always fell through to the
  // "no available facts" empty state.
  function renderEvidence(context) {
    const box = $("#evidence-body");
    if (!context) {
      box.innerHTML = `<p class="empty-note">No recovery context available yet.</p>`;
      return;
    }
    const facts = [];
    const independentStatus = context.validation_metadata?.independent_objective_validation?.status;
    if (independentStatus) {
      facts.push(["Independent validation", independentStatus]);
    }
    if (available(context.objective_value_and_cost_breakdown_usd)) {
      const cb = context.objective_value_and_cost_breakdown_usd.value;
      facts.push(["Total objective (USD)", fmtUsd(cb.total_objective)]);
    }
    if (available(context.cancellation_decisions)) {
      facts.push(["Cancelled flights", context.cancellation_decisions.value.length]);
    }
    if (available(context.ml_predictions_and_confidence)) {
      facts.push(["Flights scored by ML", context.ml_predictions_and_confidence.value.flights_scored]);
    }
    if (!facts.length) {
      box.innerHTML = `<p class="empty-note">Recovery context has no available facts for this run (see solver status).</p>`;
      return;
    }
    box.innerHTML = facts
      .map(([k, v]) => `<div class="evidence-fact"><div class="evidence-k">${k}</div><div class="evidence-v">${v}</div></div>`)
      .join("");
  }

  async function handleAssistantSubmit(e) {
    e.preventDefault();
    const input = $("#chat-input");
    const question = input.value.trim();
    if (!question) return;
    appendChat("user", escapeHtml(question));
    input.value = "";

    const run = state.runsByScenario[state.activeScenario];
    if (!run || !run.pipeline_result) {
      appendChat("system", "No recovery run exists yet for the active scenario. Run recovery first, then ask about its decisions.");
      return;
    }
    appendChat("system", "Validating against backend recovery context…");
    try {
      const resp = await AirRecoverAPI.explain({ pipelineResult: run.pipeline_result, question });
      // Remove the transient "validating" message
      $("#chat-log").lastElementChild?.remove();
      renderEvidence(resp.recovery_context);
      // explain_recovery_result() (src/assistant/recovery_explanation.py) never
      // returns a top-level "text" field -- its real, validated schema is
      // {status, summary, claims[], limitations[], unsupported_requests[],
      // model, latency_sec} (see llm_response_validation.py TOP_LEVEL_KEYS).
      // Checking resp.explanation.text here always misses, so a real,
      // successfully-validated explanation used to fall straight through to
      // the raw-JSON-dump fallback below instead of ever being read.
      if (resp.explanation && typeof resp.explanation.summary === "string") {
        const exp = resp.explanation;
        const claims = (exp.claims || [])
          .map((c) => `<li>${escapeHtml(c && typeof c.text === "string" ? c.text : JSON.stringify(c))}</li>`)
          .join("");
        const limitations = (exp.limitations || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("");
        const unsupported = (exp.unsupported_requests || []).map((u) => `<li>${escapeHtml(u)}</li>`).join("");
        appendChat(
          "assistant",
          `<span class="tag-llm">LLM explanation · backend-validated</span>${escapeHtml(exp.summary)}` +
            (claims ? `<ul class="chat-claims">${claims}</ul>` : "") +
            (limitations ? `<p class="chat-sub">Limitations:</p><ul>${limitations}</ul>` : "") +
            (unsupported ? `<p class="chat-sub">Not covered:</p><ul>${unsupported}</ul>` : "")
        );
      } else if (resp.explanation && typeof resp.explanation === "object") {
        // Defensive fallback only: an explanation object present but not
        // matching the documented schema above. Never silently drop it.
        appendChat("assistant", `<span class="tag-llm">LLM explanation · backend-validated</span>${escapeHtml(JSON.stringify(resp.explanation))}`);
      } else {
        appendChat(
          "system",
          `No LLM explanation is available for this result${resp.ollama_enabled ? " (validation failed or the result was ineligible)" : " — the explanation service is disabled on this backend"}. ` +
          `The evidence panel on the right reflects the backend-validated facts for the current run instead.`
        );
      }
      if (question) {
        appendChat(
          "system",
          "Note: the backend's /api/assistant/explain endpoint currently explains the latest recovery result as a whole; it does not yet accept a free-text question for targeted Q&amp;A. This is a known dependency gap, not a simulated answer."
        );
      }
    } catch (err) {
      $("#chat-log").lastElementChild?.remove();
      appendChat("system", `Assistant request failed: ${escapeHtml(err.message)}`);
    }
  }

  function escapeHtml(s) {
    const d = document.createElement("div");
    d.textContent = String(s);
    return d.innerHTML;
  }

  // ------------------------------------------------------------- init -----
  function init() {
    initNav();
    initScenarioPicker();
    initLayerControls();
    $("#run-recovery-btn").addEventListener("click", runRecovery);
    $("#refresh-compare-btn").addEventListener("click", loadScenarios);
    $("#chat-form").addEventListener("submit", handleAssistantSubmit);
    initMap();
    checkHealth();
    loadNetwork();
    loadScenarios();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
