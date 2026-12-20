// AirRecover-AI Operations Console
// All operational data (network, predictions, recovery decisions, solver
// diagnostics, LLM explanations) comes from the backend API only. This file
// renders what the backend returns; it never invents flight, cost, or
// decision data. Where the backend has no data for a view, that view shows
// an explicit empty/error/fallback state instead.

(function () {
  const ELEVATED_CANCELLATION_RISK_THRESHOLD = 0.03;
  function getCancelWatchThreshold() {
    const val = Number(typeof window !== "undefined" ? window.AIRRECOVER_CONFIG?.cancelWatchThreshold : NaN);
    return Number.isFinite(val) && val > 0 && val <= 1 ? val : ELEVATED_CANCELLATION_RISK_THRESHOLD;
  }
  const cfgTopK = Number(typeof window !== "undefined" ? window.AIRRECOVER_CONFIG?.topRiskCount : NaN);
  const TOP_RISK_COUNT = Number.isInteger(cfgTopK) && cfgTopK > 0 ? cfgTopK : 5;

  function delayWatch(p) {
    return Number.isFinite(p.delay_threshold) && p.delay_probability >= p.delay_threshold;
  }

  function cancelWatch(p) {
    return p.cancellation_probability >= (typeof getCancelWatchThreshold === "function" ? getCancelWatchThreshold() : ELEVATED_CANCELLATION_RISK_THRESHOLD);
  }

  function riskPercent(value) {
    return Number.isFinite(value) ? (100 * value).toFixed(3) + "%" : "—";
  }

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
          overview: ["Operations Overview", "Synthetic network · ML risk · recovery posture"],
          recovery: ["Recovery Management", "Solver-validated aircraft reassignment and cancellation decisions"],
          analytics: ["Analytics", "Trends derived from recovery runs executed this session"],
          assistant: ["AI Operations Assistant", "Ask about a recovery plan or explore general strategies with Qwen"],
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
      const ollamaAvailable = h.ollama_enabled && h.ollama_reachable === true && h.ollama_model_available === true;
      $("#interpret").hidden = !ollamaAvailable;
      $("#description").hidden = !ollamaAvailable;
      $("#manual-help").hidden = ollamaAvailable;
      const manualHelp = $("#manual-help");
      if (manualHelp) {
        if (!h.ollama_enabled) {
          manualHelp.textContent = "Ollama is disabled. Enter assumptions below to review a disruption manually.";
        } else if (h.ollama_reachable === false) {
          manualHelp.textContent = "Ollama is configured but unreachable. Enter assumptions below to review manually.";
        } else if (h.ollama_model_available === false) {
          manualHelp.textContent = `Ollama is reachable, but model ${h.ollama_model} is missing. Enter assumptions below manually.`;
        }
      }
      dot.className = "dot ok";
      label.textContent = "connected";
      const ollamaState = !h.ollama_enabled
        ? "ollama off"
        : h.ollama_reachable === false
          ? "ollama unreachable"
          : h.ollama_model_available === false
            ? "model missing"
            : h.ollama_reachable === true && h.ollama_model_available === true
              ? "ollama ready"
              : "ollama on";
      sub.textContent = `${window.AIRRECOVER_CONFIG.apiBase} · ${ollamaState}`;
      // Previously hardcoded as "Qwen3.5-4B" in index.html, never reflecting
      // the backend's actual configured ollama_model (AIRRECOVER_OLLAMA_MODEL
      // from /api/health) -- misleading the instant a different model is
      // configured. Render the real model name, and say plainly when the
      // service is off, unreachable, or missing the model.
      const modelBadge = $("#assistant-model-badge");
      if (modelBadge) {
        modelBadge.textContent = !h.ollama_enabled
          ? "Manual scenarios · Ollama disabled"
          : h.ollama_reachable === false
            ? `${h.ollama_model} · server unreachable`
            : h.ollama_model_available === false
              ? `${h.ollama_model} · model not installed`
              : `${h.ollama_model} · ready (drafts & explains)`;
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
    return "$" + Number(n).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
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
      $("#scope").textContent = "Origins: " + [...new Set(state.network.flights.map(f => f.origin))].join(", ")
        + " · Flights: " + state.network.flights.map(f => f.flight_id).join(", ");
      redraw();
    } catch (e) {
      $("#kpi-row").innerHTML = `<p class="error-note">Could not load network data: ${escapeHtml(e.message)}</p>`;
      $("#map").innerHTML = `<p class="error-note" style="padding:16px;">Flight network unavailable — ${escapeHtml(e.message)}</p>`;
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
        if (delayWatch(p)) delayed += 1;
        if (cancelWatch(p)) atRiskCancel += 1;
      });
    }
    row.innerHTML = `
      <div class="kpi"><div class="kpi-label">Scheduled flights</div><div class="kpi-value">${net.summary.total_flights}</div></div>
      <div class="kpi"><div class="kpi-label">Active aircraft</div><div class="kpi-value">${net.summary.total_aircraft}</div></div>
      <div class="kpi"><div class="kpi-label">Delay watch ${preds ? "≥ " + fmtPct(Object.values(preds)[0]?.delay_threshold) : ""}</div><div class="kpi-value ${delayed ? "warn" : "ok"}">${preds ? delayed : "—"}</div></div>
      <div class="kpi"><div class="kpi-label">Cancellation watch ≥ ${fmtPct(getCancelWatchThreshold())}</div><div class="kpi-value ${atRiskCancel ? "warn" : "ok"}">${preds ? atRiskCancel : "—"}</div></div>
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
    const result = state.runsByScenario[state.activeScenario]?.pipeline_result;
    const decisions = result?.recovery_decisions;
    const rows = net.flights.map(f => {
      const p = preds?.[f.flight_id];
      const floor = result?.scenario_assumptions?.delay_floors?.[f.flight_id];
      const cancelled = decisions?.cancellations.includes(f.flight_id);
      const delay = firstDelayValue(decisions?.delays_by_flight_by_scenario?.[f.flight_id],
                                    result?.scenario_assumptions?.scenario_weights);
      const outcome = cancelled ? "Cancelled" : delay == null ? "—" : delay + " min";
      const risks = p ? (delayWatch(p) ? "◆ " : "") + "Delay " + riskPercent(p.delay_probability) +
        " · " + (cancelWatch(p) ? "◆ " : "") + "Cancel " + riskPercent(p.cancellation_probability) : "Initial delay " + f.initial_delay_minutes + " min";
      const rank = p && state.mapLayer === "delay" ? p.delay_probability :
        p && state.mapLayer === "cancel" ? p.cancellation_probability :
        cancelled ? Infinity : delay ?? f.initial_delay_minutes;
      return {rank, html: `<li class="flight-row">
        <div><strong>${f.flight_id}</strong> &nbsp; ${f.origin} → ${f.destination}
        <small>${risks}</small></div>
        <div class="estimate">${outcome}${floor ? "<small>Minimum " + floor + " min</small>" : ""}</div>
      </li>`};
    });
    feed.innerHTML = rows.sort((a,b) => b.rank - a.rank).map(row => row.html).join("");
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
    const tiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors",
    }).addTo(state.map);
    tiles.on("tileerror", () => {
      $("#map").setAttribute("title", "Some map tiles unavailable");
      $(".map-legend").dataset.tiles = "Some map tiles unavailable";
    });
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
          color = cancelWatch(p) ? "#E8544B" : "#232B52";
          opacity = cancelWatch(p) ? 0.85 : 0.12;
        } else if (layer === "delay") {
          color = delayWatch(p) ? "#F2A33C" : "#232B52";
          opacity = delayWatch(p) ? 0.85 : 0.12;
        } else {
          if (cancelWatch(p)) { color = "#E8544B"; opacity = 0.7; }
          else if (delayWatch(p)) { color = "#F2A33C"; opacity = 0.6; }
        }
      }
      const line = L.polyline([[o.lat, o.lon], [d.lat, d.lon]], { color, weight, opacity }).bindTooltip(
        `${f.flight_id}: ${f.origin} → ${f.destination}`
      );
      line.addTo(state.map);
      if (p && ((layer !== "delay" && cancelWatch(p)) || (layer !== "cancel" && delayWatch(p)))) {
        line.setStyle({weight: 3});
      }
      state.mapMarkers.push(line);
    });
  }

  function initLayerControls() {
    $$("#layer-controls .chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $$("#layer-controls .chip").forEach((c) => c.classList.remove("is-active"));
        chip.classList.add("is-active");
        state.mapLayer = chip.dataset.layer;
        renderFeed();
        renderMap();
      });
    });
  }

  // --------------------------------------------------------- scenarios ----
  let revision = 0;
  let busy = false;
  function lock(value) {
    busy = value;
    for (const id of ["run-recovery-btn", "scenario-select", "refresh-compare-btn", "interpret"]) {
      $("#" + id).disabled = value;
    }
    const proposalBtn = $("#proposal button");
    if (proposalBtn) proposalBtn.disabled = value;
    $("#run-recovery-btn").textContent = value ? "Working…" :
      state.activeScenario === "custom" ? "Review custom…" : "Run Recovery";
  }

  function describe(custom) {
    return [custom.type, custom.severity, [...(custom.airports || []), ...(custom.flights || [])].join(", "),
      custom.duration_min + " min window", custom.delay_min + " min minimum delay"].join(" · ");
  }

  // One unambiguous referent, held only while this run's chat is visible.
  function contextualQuestion(question, flight) {
    if (!flight || /\bF\d+\b/i.test(question)) return question;
    return question.replace(/\b(its|it|that flight|this flight)\b/i,
      word => flight + (word.toLowerCase() === "its" ? "'s" : ""));
  }

  function singleFlight(text) {
    const ids = new Set(text.toUpperCase().match(/\bF\d+\b/g) || []);
    return ids.size === 1 ? [...ids][0] : "";
  }

  function aircraftExposure(assignments, flights) {
    const totals = new Map();
    for (const row of assignments) {
      if (row.cancelled) continue;
      const delay = flights.find(f => f.id === row.flight_id)?.delay;
      if (!row.assigned_aircraft || !Number.isFinite(delay))
        return "Incomplete assignment or delay data prevents a fleet comparison.";
      totals.set(row.assigned_aircraft, (totals.get(row.assigned_aircraft) || 0) + delay);
    }
    if (!totals.size) return "No operated aircraft to compare.";
    return "Sum of displayed delay minutes across operated flights by assigned aircraft. " +
      "This measures exposure. It cannot establish causation.\n" +
      [...totals].sort((a,b) => b[1] - a[1]).map(([id, minutes]) =>
        id + " · " + minutes.toFixed(1) + " min").join("\n");
  }

  function scenarioQuestion(question) {
    return /\b(what if|what happens if|what would happen if|lasts another|simulate|suppose|imagine|extend the disruption)\b/i.test(question);
  }

  function advisoryIntent(text, previous) {
    if (/\b(?:f\d+|ac\d+|solver|this plan|this run|our recovery|currently|right now|confirm that|how many|what if|simulate|force|override)\b/i.test(text)) return false;
    return /\b(?:cloud|multi-cloud|aws|azure|migration|migrate|failover|redundancy|resilience|continuity|communications?|communicate|reinforcement learning|disaster recovery|cybersecurity)\b/i.test(text)
      || /^(?:how (?:can|should|do) (?:airlines|we)|should we|what are the (?:advantages|disadvantages)|what additional data)/i.test(text)
      || Boolean(previous && /^(?:why\??$|how so|what about|and what|elaborate|tell me more|what are the (?:drawbacks|risks|trade-offs))/i.test(text));
  }

  async function showAdvice(question, log) {
    const request = ++revision;
    const button = $("#chat-form button");
    button.disabled = true;
    const pending = appendChat("system", "Asking local Qwen for general guidance…");
    try {
      const reply = await AirRecoverAPI.advice(question, log.dataset.topic || "");
      if (request !== revision) return;
      if (reply.kind !== "advisory") {
        appendChat("system", escapeHtml(reply.answer));
        return;
      }
      log.dataset.topic = question;
      appendChat("assistant", '<span class="tag-llm">Qwen advisory · general guidance · no live or solver verification</span>' +
        escapeHtml(reply.answer));
    } catch (err) {
      if (request === revision) appendChat("system", escapeHtml(err.message));
    } finally {
      pending?.remove();
      button.disabled = false;
    }
  }

  function answerFromRun(run, question) {
    const result = run.pipeline_result;
    const decisions = result.recovery_decisions;
    if (!decisions) return result.message;
    const costs = decisions.cost_breakdown_usd;
    const predictions = result.ml_predictions?.predictions || [];
    const floors = result.scenario_assumptions?.delay_floors || {};
    const scope = Object.entries(floors).map(([id, min]) => id + " ≥ " + min + " min");
    const flights = decisions.aircraft_assignments.filter(a => !a.cancelled).map(a => ({
      id: a.flight_id,
      delay: firstDelayValue(decisions.delays_by_flight_by_scenario[a.flight_id],
                             result.scenario_assumptions?.scenario_weights)
    })).filter(a => a.delay != null).sort((a,b) => b.delay - a.delay);
    const longest = flights.length ? "Longest expected delay · " +
      flights.filter(f => f.delay === flights[0].delay).map(f => f.id).join(", ") +
      " (" + flights[0].delay + " min)." : "No operated flight delay available.";
    const cancelled = decisions.cancelled_flights + " cancelled" +
      (decisions.cancellations.length ? " (" + decisions.cancellations.join(", ") + ")" : "");
    const summary = [scope.length ? "Direct delay assumptions · " + scope.join(", ") : "",
      decisions.operated_flights + " operated · " + cancelled + " · " +
      decisions.reassigned_flights + " reassigned.", "Total recovery cost " +
      fmtUsd(costs.total_objective) + ".", longest].filter(Boolean).join("\n");
    const q = question.toLowerCase().trim().replace(/[?.!]+$/, "");
    const ids = [...new Set(q.toUpperCase().match(/\bF\d+\b/g) || [])];
    const validation = run.recovery_context.validation_metadata;
    if (/\b(change|set|force|override|modify|mutate|edit)\b.*\b(solver|result|plan|cancel|decision|delay|assignment)/.test(q)) {
      return "I cannot modify solver decisions. The recovery plan is read-only and produced by the deterministic MILP optimizer. To explore different assumptions, create a new confirmed hypothetical scenario in the disruption editor.";
    }
    if (/\b(passengers?|connections?|crew)\b/.test(q))
      return "This run has no passenger itineraries, connection outcomes or crew schedules. Those impacts cannot be quantified.";
    if (/currently experiencing|confirm that|real.time outage/.test(q))
      return "This dashboard models hypothetical disruptions and cannot verify live incidents.";
    if (/\b(what if|what happens if|lasts another|simulate|instead)\b/.test(q) ||
        /would.*(cancel|save)|could.*save|cheaper to/.test(q))
      return "An alternative needs its own confirmed solve. The editor supports minimum departure delays. Forced cancellations and outage effects are unavailable.";
    if (/\b(cancel|reassign|ground)\s+(flight\s+)?f\d+/.test(q))
      return "I cannot modify solver decisions. This plan is read-only.";
    if (!ids.length && /\b(aircraft|tail)\b/.test(q) && /most delay|delay burden|contribut|exposure|accumulat/.test(q))
      return aircraftExposure(decisions.aircraft_assignments, flights);
    if (!ids.length && /financial trade.?off|cost trade.?off|why.*(?:operat|cancel|all flights)/.test(q)) {
      const status = result.status === "optimal"
        ? "The solver found a minimum-cost plan under the modeled constraints."
        : "The selected plan has no confirmed optimality guarantee.";
      const portion = value => costs.total_objective > 0 && Number.isFinite(value)
        ? " (" + (100 * value / costs.total_objective).toFixed(1) + "%)" : "";
      return [status, decisions.operated_flights + " operated · " + cancelled + ".",
        "Total " + fmtUsd(costs.total_objective),
        "Expected delay " + fmtUsd(costs.expected_delay_cost) + portion(costs.expected_delay_cost),
        "Excess-delay penalties " + fmtUsd(costs.expected_excess_penalty) + portion(costs.expected_excess_penalty),
        "Cancellation " + fmtUsd(costs.cancellation_cost),
        "The objective balances delay costs against cancellation penalties. Pricing a specific alternative requires another solve."].join("\n");
    }
    if (!ids.length && /ceo|executive briefing|brief.*manager/.test(q))
      return summary + "\nReview the most delayed departures and check aircraft turnaround margins before assessing knock-on effects.";
    if (!ids.length && /domino|knock.on|downstream|vulnerabilit/.test(q))
      return longest + "\nA late arrival can affect the next departure on the same aircraft if it consumes the turnaround buffer. Check the next rotation before inferring a cascade. This result alone cannot establish propagation.";
    if (!ids.length && /prioriti[sz]|weakest point|biggest concern/.test(q) && !/risk|cost|probabilit|aircraft/.test(q))
      return "Using expected departure delay as the priority criterion, review the longest delay first.\n" +
        longest + "\nCheck turnaround buffers before assuming a downstream impact.";
    if (/\b(domino|cascade|propagat\w*|knock.on|downstream|trade.off|tradeoff|weakest|manager|ceo|vulnerab\w*|consequences|prioriti[sz]\w*)\b/.test(q))
      return null;
    if (/\b(why|how come)\b/.test(q) && !ids.length) return null;
    if (ids.length) {
      if (/cost|price|saving/.test(q)) return null;
      return ids.map(id => {
        const a = decisions.aircraft_assignments.find(row => row.flight_id === id);
        if (!a) return id + " is outside this run.";
        const p = predictions.find(row => row.flight_id === id);
        const delay = flights.find(row => row.id === id)?.delay;
        if (/probabilit|risk|chance|likely/.test(q) && /cancel|delay|late/.test(q)) {
          const metrics = [];
          if (/cancel/.test(q)) metrics.push(["cancellation", p?.cancellation_probability]);
          if (/delay|late/.test(q)) metrics.push(["delay", p?.delay_probability]);
          return id + " · base ML " + metrics.map(([name, value]) =>
            name + " risk " + (Number.isFinite(value) ? riskPercent(value) : "unavailable")).join(" · ") +
            (floors[id] && /delay|late/.test(q) ? ". The scenario separately sets a " + floors[id] + " min minimum." : ".");
        }
        if (/aircraft|assigned|tail number/.test(q) && !/why/.test(q))
          return id + (a.cancelled ? " was cancelled." : a.assigned_aircraft
            ? " is assigned to " + a.assigned_aircraft + "." : " has no recorded assignment.");
        if (/delay/.test(q) && !/why|minimum|floor/.test(q))
          return id + (delay == null ? " has no recorded expected delay." : " has an expected departure delay of " + delay + " min.");
        return [id + (a.cancelled ? " was cancelled." : " operates on " + a.assigned_aircraft +
          (a.reassigned ? " after reassignment from " + a.original_aircraft : "") + "."),
          floors[id] ? "Confirmed minimum departure delay · " + floors[id] + " min." : "",
          delay != null ? "Expected departure delay · " + delay + " min." : "",
          p ? "Base ML estimates · delay " + riskPercent(p.delay_probability) +
            " · cancellation " + riskPercent(p.cancellation_probability) : "",
          /why/.test(q) ? "The run records the chosen plan. A causal comparison requires an alternative solve." : ""
        ].filter(Boolean).join("\n");
      }).join("\n\n");
    }
    if (/difference.*cancellation probability|cancellation probability.*decision/.test(q)) {
      return "Cancellation probability is an uncalibrated, low-confidence ML risk score (PR-AUC ~0.025–0.045) used as a scenario input, not a decision.\nActual cancellations are deterministic MILP optimizer choices based on operating costs, delay/excess-delay penalties ($1.20/min and $6.00/min above 60 min), cancellation penalty ($600/flight), and aircraft feasibility constraints.\nSolver outcome · " + cancelled + ".";
    }
    if (/risk|chance|likely|probabilit|watch|monitor/.test(q)) {
      if (!predictions.length) return "No model scores available for this run.";
      const rank = (test, field) => predictions.filter(test).sort((a,b) => b[field] - a[field])
        .map(p => p.flight_id + " (" + riskPercent(p[field]) + ")").join(", ") || "none";
      const topRank = (field) => [...predictions].sort((a,b) => b[field] - a[field])
        .slice(0, TOP_RISK_COUNT)
        .map(p => p.flight_id + " (" + riskPercent(p[field]) + ")").join(", ") || "none";
      const delay = /delay|late/.test(q), cancel = /cancel/.test(q);
      return ["Base ML estimates before scenario adjustments",
        delay || !cancel ? "Delay watch (absolute ≥ " + fmtPct(predictions[0].delay_threshold) + ") · " +
          rank(delayWatch, "delay_probability") +
          "\nTop relative delay scores · " + topRank("delay_probability") : "",
        cancel || !delay ? "Cancellation watch (absolute ≥ " + fmtPct(getCancelWatchThreshold()) +
          ") · " + rank(cancelWatch, "cancellation_probability") +
          "\nTop relative cancellation scores (not high absolute risk) · " + topRank("cancellation_probability") +
          "\nCancellation scores are uncalibrated and low-confidence. Solver outcome · " + cancelled + "." : ""
      ].filter(Boolean).join("\n");
    }
    if (/validat|constraint|verified|cross.check/.test(q) && validation)
      return "C1–C10 constraints · " + validation.c1_c10_solution_validation.outcome +
        "\nIndependent objective check · " + validation.independent_objective_validation.status +
        "\n" + validation.independent_objective_validation.reason;
    if (/why|how come/.test(q)) return null;
    if (/cost|expense|breakdown|how much/.test(q))
      return ["Total recovery cost · " + fmtUsd(costs.total_objective),
        "Expected delay · " + fmtUsd(costs.expected_delay_cost),
        "Penalty for delays beyond 60 min · " + fmtUsd(costs.expected_excess_penalty),
        "Cancellation · " + fmtUsd(costs.cancellation_cost)].join("\n");
    if (/longest|highest delay|most delayed|worst delay/.test(q)) return longest;
    if (/cancel/.test(q)) return "Solver decisions · " + cancelled + ".";
    if (/reassign|swap/.test(q)) return decisions.reassignments.map(a =>
      a.flight_id + " · " + a.from + " → " + a.to).join("\n") || "All operated flights kept their assigned aircraft.";
    if (/summar|overview|brief|impact|affected|disruption|what happened/.test(q)) return summary;
    return null;
  }

  function redraw() {
    revision++;
    const run = state.runsByScenario[state.activeScenario];
    const config = run?.configuration;
    const d = run?.pipeline_result?.recovery_decisions;
    const label = state.scenarios.find(p => p.id === state.activeScenario)?.label || state.activeScenario;
    const selection = $("#selection");
    selection.replaceChildren();
    if (run) {
      const detail = document.createElement("details");
      const summary = document.createElement("summary");
      const scope = config.custom ? describe(config.custom) : label;
      summary.textContent = [scope, run.pipeline_result.status.replaceAll("_", " "),
        d ? fmtUsd(d.cost_breakdown_usd.total_objective) + " total" : "Plan unavailable",
        d ? d.cancelled_flights + " cancelled" : ""].filter(Boolean).join("   ·   ");
      detail.append(summary, document.createTextNode([
        "Run " + run.run_id, "Delay ×" + config.delay_scale, "Cancellation ×" + config.cancel_scale,
        "Budget " + (config.budget_usd == null ? "uncapped" : fmtUsd(config.budget_usd)),
        run.pipeline_result.ml_predictions?.note].join(" · ")));
      selection.append(detail);
    } else {
      selection.textContent = label + " · no selected run";
    }
    const log = $("#chat-log");
    const key = run?.run_id || state.activeScenario;
    if (log.dataset.run !== key) {
      log.dataset.run = key;
      delete log.dataset.flight;
      delete log.dataset.topic;
      log.replaceChildren();
      if (d) {
        appendChat("assistant", '<span class="tag-llm">Recovery summary · solver data</span>' +
          escapeHtml(answerFromRun(run, "summary")));
        for (const question of ["Which flights should I monitor?", "Cost breakdown", "Longest expected delay", "Validation"]) {
          const button = document.createElement("button");
          button.className = "chip";
          button.textContent = question;
          button.onclick = () => {
            $("#chat-input").value = question;
            $("#chat-form").requestSubmit();
          };
          log.append(button);
        }
      } else {
        appendChat("system", escapeHtml(run?.pipeline_result.message ||
          "Choose Run Recovery above or open the disruption editor. Your plan summary will appear here."));
      }
    }
    renderEvidence(run?.recovery_context);
    renderKpis();
    renderMap();
    renderFeed();
    renderRecoveryView();
    renderCompareTable();
    if ($("#view-analytics").classList.contains("is-active")) renderAnalytics();
  }

  async function loadScenarios() {
    if (busy) return;
    lock(true);
    const select = $("#scenario-select");
    try {
      const data = await AirRecoverAPI.scenarios();
      state.scenarios = data.presets;
      select.replaceChildren(...data.presets.map(p => new Option(p.label, p.id)));
      state.runsByScenario = Object.fromEntries(data.recent_runs.map(r => [r.scenario_preset, r]));
      const saved = sessionStorage.getItem("airrecover.selected");
      const match = data.recent_runs.find(r => r.run_id === saved);
      if (match) state.activeScenario = match.scenario_preset;
      select.value = state.activeScenario;
      redraw();
      if (saved && !match) $("#selection").prepend("Previous run replaced or expired. Showing latest. ");
    } catch (e) {
      state.runsByScenario = {};
      redraw();
      $("#selection").textContent = "Scenarios unavailable: " + e.message;
    } finally {
      lock(false);
    }
  }

  function selectScenario(key) {
    state.activeScenario = key;
    $("#scenario-select").value = key;
    sessionStorage.setItem("airrecover.selected", state.runsByScenario[key]?.run_id || "");
    redraw();
  }

  function fillDraft(draft) {
    for (const el of $("#proposal").querySelectorAll("input")) {
      el.value = draft?.[el.name] ?? "";
    }
  }

  function initScenarioPicker() {
    $("#scenario-select").addEventListener("change", e => {
      selectScenario(e.target.value);
      lock(false);
    });
    $("#description").oninput = () => {
      fillDraft({});
      $("#proposal-note").textContent = "";
    };
    $("#interpret").onclick = async () => {
      if (busy) return;
      lock(true);
      const note = $("#proposal-note");
      note.textContent = "Interpreting…";
      fillDraft({});
      $("#description").disabled = true;
      try {
        const result = await AirRecoverAPI.propose($("#description").value);
        fillDraft(result.draft);
        note.textContent = result.missing.length ? "Please specify " + result.missing.join(", ") :
          "Check every assumption before reviewing.";
      } catch (error) {
        note.textContent = error.message;
      } finally {
        $("#description").disabled = false;
        lock(false);
      }
    };
    $("#proposal").onsubmit = async e => {
      e.preventDefault();
      if (busy) return;
      const custom = Object.fromEntries(new FormData(e.target));
      for (const key of ["flights", "airports"]) {
        custom[key] = custom[key].toUpperCase().split(/[,\s]+/).filter(Boolean);
      }
      for (const key of ["duration_min", "delay_min"]) custom[key] = Number(custom[key]);
      lock(true);
      const note = $("#proposal-note");
      note.textContent = "Checking network…";
      try {
        const preview = await AirRecoverAPI.preview(custom);
        note.textContent = "Affected departures: " + preview.affected.join(", ");
        if (window.confirm([preview.limitation, describe(custom),
                            note.textContent, "Run this hypothetical scenario?"].join("\n"))) {
          await execute("custom", custom);
          if (state.runsByScenario.custom?.pipeline_result.recovery_decisions) {
            $("#editor").open = false;
            note.textContent = "";
            $("#view-title").scrollIntoView({block: "nearest"});
          } else {
            note.textContent = state.runsByScenario.custom?.pipeline_result.message || $("#selection").textContent;
          }
        }
      } catch (error) {
        note.textContent = error.message;
      } finally {
        lock(false);
      }
    };
  }

  async function runRecovery() {
    if (busy) return;
    if (state.activeScenario === "custom") {
      $('[data-view="assistant"]').click();
      $("#editor").open = true;
      const previous = state.runsByScenario.custom?.configuration.custom;
      if (previous && !$("#proposal input").value) fillDraft(previous);
      $("#editor").scrollIntoView();
      return;
    }
    lock(true);
    try {
      await execute(state.activeScenario);
    } finally {
      lock(false);
    }
  }

  async function execute(key, custom) {
    delete state.runsByScenario[key];
    selectScenario(key);
    $("#selection").textContent = "Running " + key + "…";
    try {
      const result = await AirRecoverAPI.runRecovery({scenarioPreset: key, custom});
      if (!result.run_id || result.scenario_preset !== key || !result.pipeline_result?.status ||
          !result.configuration || !result.recovery_context) throw new Error("Invalid run response");
      state.runsByScenario[key] = result;
      state.runHistory.push({...result, scenario: key});
      selectScenario(key);
    } catch (error) {
      delete state.runsByScenario[key];
      redraw();
      $("#selection").textContent = "Run unavailable: " + error.message;
    }
  }

  function statusPill(status) {
    const safe = String(status ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
    const s = String(status || "").toLowerCase();
    if (s === "optimal" || s === "success" || s === "passed") return `<span class="status-pill status-ok">${safe}</span>`;
    if (s.includes("infeasible") || s.includes("fail") || s.includes("error")) return `<span class="status-pill status-crit">${safe}</span>`;
    return `<span class="status-pill status-warn">${safe}</span>`;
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
      <div class="solver-stat"><span class="k">Solve time</span><span class="v">${Number.isFinite(diag.solve_time_sec) ? diag.solve_time_sec.toFixed(2) + "s" : "—"}</span></div>
      <div class="solver-stat"><span class="k">Independent validation</span><span class="v">${
        renderIndependentValidationStatus(ctx)
      }</span></div>
    `;

    const decisions = pr.recovery_decisions;
    if (!decisions) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-note">Solver produced no recovery plan for this scenario (status: ${pr.status}).</td></tr>`;
      metricsBox.innerHTML = `<p class="empty-note">${escapeHtml(pr.message || "No validated plan available")}</p>`;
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
        const status = cancelled ? "Cancelled" : a.reassigned ? "Reassigned" : "Original tail";
        const pillClass = cancelled ? "status-crit" : a.reassigned ? "status-warn" : "status-ok";
        return `<tr>
          <td>${escapeHtml(a.flight_id)}</td>
          <td>${escapeHtml(f.origin ?? "—")}</td>
          <td>${escapeHtml(f.destination ?? "—")}</td>
          <td>${escapeHtml(a.assigned_aircraft ?? "—")}${a.reassigned ? ` <span style="color:var(--muted-dim)">(was ${escapeHtml(a.original_aircraft)})</span>` : ""}</td>
          <td><span class="status-pill ${pillClass}">${escapeHtml(status)}</span></td>
          <td>${cancelled ? "—" : delayVal ?? "—"}</td>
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
    if (!window.Chart) { $("#perf-metrics").textContent = "Charts unavailable"; return; }
    const theme = chartTheme();
    const history = state.runHistory.filter(r => r.pipeline_result.recovery_decisions);

    // Trend: total objective & cancellations across runs executed this session, in order run.
    destroyChart("trend");
    const trendLabels = history.map((h, i) => `Run ${i + 1} · ${h.scenario}`);
    const cancelSeries = history.map((h) => (h.pipeline_result?.recovery_decisions?.cancellations || []).length);
    const delaySeries = history.map((h) => {
      const avg = averageDelay(
        h.pipeline_result?.recovery_decisions?.delays_by_flight_by_scenario || {},
        h.pipeline_result?.scenario_assumptions?.scenario_weights
      );
      return avg === null ? null : Math.round(avg);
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
      emptyCanvasNote("chart-trend", "No successful recovery runs this session.");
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
          datasets: [{ label: "Aircraft", data: [usedTails, Math.max(totalTails - usedTails, 0)], backgroundColor: ["#4FD1E8", "#232B52"] }],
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
    if (latestRun?.pipeline_result.recovery_decisions) {
      const d = latestRun.pipeline_result.recovery_decisions;
      const diag = latestRun.pipeline_result.solver_diagnostics || {};
      perf.innerHTML = `
        <div class="metric-row"><span class="metric-label">Operated flights</span><span class="metric-value">${d?.operated_flights ?? "—"}</span></div>
        <div class="metric-row"><span class="metric-label">Cancelled flights</span><span class="metric-value">${(d?.cancellations || []).length}</span></div>
        <div class="metric-row"><span class="metric-label">Reassignment rate</span><span class="metric-value">${d ? fmtPct((d.reassignments || []).length / Math.max(d.operated_flights || 1, 1)) : "—"}</span></div>
        <div class="metric-row"><span class="metric-label">Solver objective</span><span class="metric-value">${fmtUsd(cb?.total_objective)}</span></div>
        <div class="metric-row"><span class="metric-label">Solve time</span><span class="metric-value">${Number.isFinite(diag.solve_time_sec) ? diag.solve_time_sec.toFixed(2) + "s" : "—"}</span></div>
      `;
    } else {
      perf.innerHTML = `<p class="empty-note">Run a recovery scenario to populate operational performance metrics.</p>`;
    }
  }

  function chartOpts(theme, stacked) {
    return {
      scales: {
        x: { ticks: { autoSkip: !stacked, color: theme.color }, grid: { color: theme.grid } },
        y: { title: {display: true, text: stacked ? "USD" : "Flights / minutes", color: theme.color}, ticks: { color: theme.color }, grid: { color: theme.grid } },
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
    return div;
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
    const constraints = context.validation_metadata?.c1_c10_solution_validation;
    if (constraints) facts.push(["Constraint validation C1–C10", constraints.outcome]);
    const independentStatus = context.validation_metadata?.independent_objective_validation?.status;
    if (independentStatus) {
      facts.push(["Independent validation", independentStatus]);
      facts.push(["Objective check", context.validation_metadata.independent_objective_validation.reason]);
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
      .map(([k, v]) => `<div class="evidence-fact"><div class="evidence-k">${k}</div><div class="evidence-v">${escapeHtml(String(v))}</div></div>`)
      .join("");
  }

  async function handleAssistantSubmit(e) {
    e.preventDefault();
    const input = $("#chat-input");
    const original = input.value.trim();
    const log = $("#chat-log");
    const advice = $("#answer-mode").value === "advice" || advisoryIntent(original, log.dataset.topic);
    const question = !advice && /\b(it|its|that flight|this flight)\b/i.test(original) && /risk|delay|probabilit|cancel|aircraft|assignment|operate/i.test(original)
      ? contextualQuestion(original, log.dataset.flight) : original;
    if (!question || $("#chat-form button").disabled) return;
    appendChat("user", escapeHtml(original));
    input.value = "";

    if (advice) {
      delete log.dataset.flight;
      await showAdvice(original, log);
      return;
    }
    delete log.dataset.topic;
    const run = state.runsByScenario[state.activeScenario];
    if (!run || !run.pipeline_result) {
      appendChat("system", "No recovery run exists yet for the active scenario. Run recovery first, then ask about its decisions.");
      return;
    }
    delete log.dataset.flight;
    if (scenarioQuestion(question) && !/passenger|connection|forced cancellation|cancel (flight )?f\d+/i.test(question)) {
      const editor = $("#editor");
      editor.open = true;
      const description = $("#description");
      if (!description.value && !Array.from($("#proposal").querySelectorAll("input")).some(el => el.value)) {
        description.value = question;
      }
      appendChat("system", "Review the disruption editor. Existing drafts are preserved. Specify departures, duration and minimum delay before confirming. No new solve has run.");
      editor.scrollIntoView({block: "nearest"});
      return;
    }
    const direct = answerFromRun(run, question);
    if (direct) {
      const focus = singleFlight(direct);
      if (focus && run.pipeline_result.recovery_decisions?.aircraft_assignments.some(a => a.flight_id === focus))
        log.dataset.flight = focus;
      appendChat("assistant", '<span class="tag-llm">Selected run · recorded data</span>' + escapeHtml(direct));
      return;
    }
    const request = ++revision;
    $("#chat-form button").disabled = true;
    const pendingEl = appendChat("system", "Validating against backend recovery context…");
    try {
      const resp = await AirRecoverAPI.explain({ runId: run.run_id, question });
      if (request !== revision) return;
      // Remove the exact transient "validating" message
      pendingEl?.remove();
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
        log.dataset.flight = singleFlight((exp.claims || []).map(c => c.text).join(" "));
        const claims = (exp.claims || [])
          .map(c => c.facts?.some(f => f.type === "independent_validation")
            ? {text: "Independent objective check · " + (resp.recovery_context?.validation_metadata?.independent_objective_validation?.status || "unavailable")} : c)
          .map((c) => `<li>${escapeHtml(c && typeof c.text === "string" ? c.text : JSON.stringify(c))}</li>`)
          .join("");
        const limitations = (exp.limitations || []).map((l) => `<li>${escapeHtml(l)}</li>`).join("");
        const unsupported = (exp.unsupported_requests || []).map((u) => `<li>${escapeHtml(u)}</li>`).join("");
        appendChat(
          "assistant",
          `<span class="tag-llm">Qwen selection · verified run evidence</span>${escapeHtml(exp.summary)}` +
            (claims ? `<ul class="chat-claims">${claims}</ul>` : "") +
            (limitations ? `<p class="chat-sub">Limitations:</p><ul>${limitations}</ul>` : "") +
            (unsupported ? `<p class="chat-sub">Not covered:</p><ul>${unsupported}</ul>` : "")
        );
      } else {
        const label = resp.ollama_enabled ? "Verified AI reply unavailable · run data" : "Run data · Ollama off";
        appendChat("assistant", '<span class="tag-llm">' + label + '</span>' +
          escapeHtml("I could not verify that interpretation. Here is the selected plan for reference.\n" + answerFromRun(run, "summary")));
      }
    } catch (err) {
      if (request !== revision) return;
      pendingEl?.remove();
      appendChat("system", "Assistant request failed: " + escapeHtml(err.message));
    } finally {
      $("#chat-form button").disabled = false;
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
    $("#answer-mode").onchange = () => { delete $("#chat-log").dataset.topic; };
    $("#chat-form").addEventListener("submit", handleAssistantSubmit);
    if (window.L) initMap();
    else $("#map").textContent = "Map unavailable";
    checkHealth();
    loadNetwork();
    loadScenarios();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
