#!/usr/bin/env node
// Focused regression checks for the AirRecover-AI frontend integration fixes.
//
// frontend/app.js is a plain browser script (no module system, no bundler,
// no test framework in this repo -- see package.json). To keep these
// checks lightweight and dependency-free, pure helper functions are
// extracted from the file's source by name and evaluated in isolation
// (they have no DOM dependency), while fixes that are structural (which
// context field a renderer reads, which tile URL is used, which run a
// chart reads from) are verified by inspecting the source directly. This
// avoids adding a DOM/testing dependency (jsdom, jest, etc.) for a static,
// un-bundled frontend.
//
// Run with: node tests/frontend/test_frontend_integration_fixes.js

const fs = require("fs");
const path = require("path");
const assert = require("assert");

const APP_JS_PATH = path.join(__dirname, "..", "..", "frontend", "app.js");
const src = fs.readFileSync(APP_JS_PATH, "utf8");
// Structural checks below should look at actual code, not prose in
// comments (which may legitimately mention an old/wrong path while
// explaining the fix). Strip // line comments only -- the negative
// lookbehind on ":" keeps "https://..." URLs intact (a bare line-comment
// stripper would truncate them at the "//").
const code = src.replace(/(?<!:)\/\/[^\n]*/g, "");

let failures = 0;
function check(name, fn) {
  try {
    fn();
    console.log(`PASS: ${name}`);
  } catch (err) {
    failures += 1;
    console.error(`FAIL: ${name}`);
    console.error(`      ${err.message}`);
  }
}

function extractFunction(fnName) {
  // Grabs a top-level `function <fnName>(...) { ... }` block by brace
  // counting, so it works regardless of body length/nesting. Operates on
  // `code` (comments stripped) so structural assertions below only see
  // real code, never prose in explanatory comments.
  const startMatch = code.match(new RegExp(`function ${fnName}\\([^)]*\\)\\s*\\{`));
  if (!startMatch) {
    throw new Error(`could not find function ${fnName} in app.js`);
  }
  const start = startMatch.index;
  let depth = 0;
  let i = start;
  for (; i < code.length; i++) {
    if (code[i] === "{") depth += 1;
    else if (code[i] === "}") {
      depth -= 1;
      if (depth === 0) {
        i += 1;
        break;
      }
    }
  }
  return code.slice(start, i);
}

// ---------------------------------------------------------------------
// Fix #2: delays_by_flight_by_scenario[flight][scenario] is an object
// ({delay_min, excess_delay_min}), not a bare number. firstDelayValue()
// must return the numeric delay_min, never the object itself.
// ---------------------------------------------------------------------
check("firstDelayValue extracts delay_min from the scenario-delay object", () => {
  const fn = extractFunction("firstDelayValue");
  const firstDelayValue = eval(`(${fn.replace(/^function firstDelayValue/, "function")})`);

  const realShape = { nominal: { delay_min: 35.4, excess_delay_min: 0 } };
  assert.strictEqual(firstDelayValue(realShape), 35, "should round and return delay_min, not the object");
  assert.notStrictEqual(typeof firstDelayValue(realShape), "object", "must never return the raw object ([object Object] bug)");

  assert.strictEqual(firstDelayValue(null), null);
  assert.strictEqual(firstDelayValue({}), null);
  assert.strictEqual(firstDelayValue({ nominal: 12 }), 12, "still supports a bare-number shape");
});

check("averageDelay computes a real mean once firstDelayValue is fixed", () => {
  const firstDelayFn = extractFunction("firstDelayValue");
  const avgFn = extractFunction("averageDelay");
  const combined = eval(`(function () {
    ${firstDelayFn}
    ${avgFn}
    return averageDelay;
  })()`);

  const delaysByFlight = {
    F001: { nominal: { delay_min: 10, excess_delay_min: 0 } },
    F002: { nominal: { delay_min: 20, excess_delay_min: 0 } },
  };
  assert.strictEqual(combined(delaysByFlight), 15, "average of 10 and 20 should be 15, not null");
});

// ---------------------------------------------------------------------
// Fix #3: map tiles must not point at the key-gated CARTO basemap URL.
// ---------------------------------------------------------------------
check("map tile source is not the API-key-gated CARTO basemap URL", () => {
  assert.ok(
    !code.includes("basemaps.cartocdn.com"),
    "CARTO's basemaps.cartocdn.com tiles now require an API key (observed returning API KEY REQUIRED)"
  );
  assert.ok(code.includes("tile.openstreetmap.org"), "expected a public, keyless tile source (OpenStreetMap)");
  assert.ok(/attribution\s*:/.test(code), "tile layer must declare attribution");
});

// ---------------------------------------------------------------------
// Fix #4: the cost breakdown bar chart's dataset needs a label, or
// tooltips render "undefined".
// ---------------------------------------------------------------------
check("cost breakdown chart dataset declares a label", () => {
  const costChartBlock = code.slice(code.indexOf("chart-cost"), code.indexOf("chart-cost") + 600);
  assert.ok(/label\s*:\s*["']/.test(costChartBlock), "chart-cost dataset must set a label (was missing, rendering tooltips as 'undefined')");
});

// ---------------------------------------------------------------------
// Fix #5: Analytics (aircraft utilization + cost breakdown) must read
// the ACTIVE scenario's run, the same run Recovery Management shows --
// not "whichever run happened to be inserted last" into runsByScenario.
// ---------------------------------------------------------------------
check("analytics latestRun is keyed by the active scenario, not insertion order", () => {
  const renderAnalyticsBody = extractFunction("renderAnalytics");
  assert.ok(
    renderAnalyticsBody.includes("state.runsByScenario[state.activeScenario]"),
    "renderAnalytics must read state.runsByScenario[state.activeScenario]"
  );
  assert.ok(
    !renderAnalyticsBody.includes("Object.values(state.runsByScenario).slice(-1)[0]"),
    "renderAnalytics must not fall back to the last-inserted run (causes Analytics vs Recovery Management cost mismatch)"
  );
});

// ---------------------------------------------------------------------
// Fix #6 / #7: the recovery context's real schema
// (src/assistant/recovery_context.py) has no context.diagnostics,
// context.decisions, or context.predictions namespace. The evidence
// panel and the solver-status independent-validation readout must use
// the real top-level fields.
// ---------------------------------------------------------------------
check("evidence panel and solver status no longer read nonexistent context.diagnostics/.decisions/.predictions", () => {
  const renderEvidenceBody = extractFunction("renderEvidence");
  assert.ok(!renderEvidenceBody.includes("context.diagnostics"), "context.diagnostics does not exist on the real recovery context");
  assert.ok(!renderEvidenceBody.includes("context.decisions"), "context.decisions does not exist on the real recovery context");
  assert.ok(!renderEvidenceBody.includes("context.predictions"), "context.predictions does not exist on the real recovery context");
  assert.ok(
    renderEvidenceBody.includes("validation_metadata") &&
      renderEvidenceBody.includes("objective_value_and_cost_breakdown_usd") &&
      renderEvidenceBody.includes("cancellation_decisions") &&
      renderEvidenceBody.includes("ml_predictions_and_confidence"),
    "renderEvidence must read the real top-level context fields"
  );
});

check("independent validation status comes from validation_metadata.independent_objective_validation.status", () => {
  assert.ok(
    code.includes("validation_metadata?.independent_objective_validation?.status") ||
      code.includes("validation_metadata.independent_objective_validation.status"),
    "must read the real field path for independent validation status"
  );
  assert.ok(
    !code.includes("diagnostics?.independent_validation") && !code.includes("diagnostics.independent_validation"),
    "must not read the nonexistent ctx.diagnostics.independent_validation path"
  );
});

// ---------------------------------------------------------------------
// Fix #8: firstDelayValue()/averageDelay() must compute the
// probability-weighted expected delay across every retained scenario
// (Σ weight × delay_min), using pipeline_result.scenario_assumptions
// .scenario_weights -- not `Object.values(byScenario)[0]`, which always
// picked the "nominal" key (fixed first by scenario_framework.py's dict
// insertion order) and so never varied across scenario presets.
// ---------------------------------------------------------------------
check("firstDelayValue computes the probability-weighted expected delay across scenarios", () => {
  const fn = extractFunction("firstDelayValue");
  const firstDelayValue = eval(`(${fn.replace(/^function firstDelayValue/, "function")})`);

  const byScenario = {
    nominal: { delay_min: 10, excess_delay_min: 0 },
    severe: { delay_min: 100, excess_delay_min: 20 },
  };
  // Weighted heavily toward "severe": expected delay should sit much
  // closer to 100 than to the "nominal"-only value of 10.
  const weighted = firstDelayValue(byScenario, { nominal: 0.1, severe: 0.9 });
  assert.strictEqual(weighted, 91, "expected 0.1*10 + 0.9*100 = 91, not the nominal-only value (10)");

  // Different weighting must produce a different result for the SAME
  // byScenario data -- proof the value actually varies with the scenario
  // preset's weights instead of being pinned to a fixed key.
  const weightedOther = firstDelayValue(byScenario, { nominal: 0.9, severe: 0.1 });
  assert.strictEqual(weightedOther, 19, "expected 0.9*10 + 0.1*100 = 19");
  assert.notStrictEqual(weighted, weightedOther, "changing scenario_weights must change the computed delay");

  // No weights available: must fall back to an average across all
  // scenario entries, never silently back to "the first one".
  assert.strictEqual(firstDelayValue(byScenario, undefined), 55, "fallback should average all entries (10, 100) -> 55");
});

check("averageDelay forwards scenario_weights through to firstDelayValue", () => {
  const firstDelayFn = extractFunction("firstDelayValue");
  const avgFn = extractFunction("averageDelay");
  const averageDelay = eval(`(function () {
    ${firstDelayFn}
    ${avgFn}
    return averageDelay;
  })()`);

  const delaysByFlight = {
    F001: { nominal: { delay_min: 0 }, severe: { delay_min: 200 } },
    F002: { nominal: { delay_min: 0 }, severe: { delay_min: 100 } },
  };
  const weights = { nominal: 0.5, severe: 0.5 };
  // F001 weighted: 0.5*0 + 0.5*200 = 100; F002 weighted: 0.5*0 + 0.5*100 = 50; mean = 75.
  assert.strictEqual(averageDelay(delaysByFlight, weights), 75);
});

check("recovery-decisions table and compare/analytics views pass scenario_assumptions.scenario_weights through", () => {
  assert.ok(
    code.includes("pr.scenario_assumptions?.scenario_weights") ||
      code.includes("pr.scenario_assumptions.scenario_weights"),
    "renderRecoveryView must read pipeline_result.scenario_assumptions.scenario_weights"
  );
  const compareCalls = (code.match(/averageDelay\(delays, scenarioWeights\)/g) || []).length;
  assert.ok(compareCalls >= 1, "renderCompareTable must call averageDelay with the run's scenario_weights");
  assert.ok(
    code.includes("h.pipeline_result?.scenario_assumptions?.scenario_weights") ||
      code.includes("h.pipeline_result.scenario_assumptions.scenario_weights"),
    "renderAnalytics trend chart must pass the run's scenario_weights to averageDelay"
  );
});

// ---------------------------------------------------------------------
check("watch boundaries use model metadata and a separate 3% cancellation review level", () => {
  const threshold = code.match(/const ELEVATED_CANCELLATION_RISK_THRESHOLD = ([0-9.]+);/)[0];
  const {delayWatch, cancelWatch} = Function(threshold + extractFunction("delayWatch") +
    extractFunction("cancelWatch") + "return {delayWatch, cancelWatch}")();
  assert.ok(delayWatch({delay_probability: .28, delay_threshold: .28}));
  assert.ok(!delayWatch({delay_probability: .28, delay_threshold: .29}));
  assert.ok(cancelWatch({cancellation_probability: .03}));
  assert.ok(!cancelWatch({cancellation_probability: .02999}));
  for (const name of ["renderKpis", "renderMap", "renderFeed", "answerFromRun"]) {
    assert.ok(extractFunction(name).includes("cancelWatch"));
    assert.ok(extractFunction(name).includes("delayWatch"));
  }
});

// LLM explanation rendering bug: explain_recovery_result()
// (src/assistant/recovery_explanation.py) never returns a top-level
// "text" field -- its real, validated schema is {status, summary,
// claims[], limitations[], unsupported_requests[], model, latency_sec}
// (see src/assistant/llm_response_validation.py TOP_LEVEL_KEYS). Checking
// `resp.explanation.text` always misses, so a real, successfully
// validated explanation used to fall straight through to a raw
// JSON.stringify() dump instead of ever being rendered properly.
// ---------------------------------------------------------------------
check("assistant explanation rendering reads the real summary/claims schema, not a nonexistent .text field", () => {
  assert.ok(
    !/resp\.explanation\.text/.test(code),
    "must not read resp.explanation.text -- explain_recovery_result() never returns that field"
  );
  assert.ok(
    /typeof resp\.explanation\.summary === "string"/.test(code),
    "must check resp.explanation.summary (the real field explain_recovery_result() returns)"
  );
  assert.ok(
    /exp\.claims/.test(code) && /exp\.limitations/.test(code) && /exp\.unsupported_requests/.test(code),
    "must render claims/limitations/unsupported_requests -- the real explanation fields -- not just a summary"
  );
});

// ---------------------------------------------------------------------
// Assistant model badge: was hardcoded "Qwen3.5-4B" in index.html,
// never reflecting the backend's actual configured ollama_model from
// /api/health -- misleading the moment a different model is configured.
// ---------------------------------------------------------------------
check("assistant model badge is wired to the real ollama_model from /api/health, not hardcoded", () => {
  const indexHtmlPath = path.join(__dirname, "..", "..", "frontend", "index.html");
  const indexHtml = fs.readFileSync(indexHtmlPath, "utf8");
  assert.ok(
    !/Qwen3\.5-4B/.test(indexHtml),
    "index.html must not hardcode a specific model name in the assistant badge"
  );
  assert.ok(
    /id="assistant-model-badge"/.test(indexHtml),
    "index.html must expose an element for app.js to update with the real model name"
  );
  assert.ok(
    /assistant-model-badge/.test(code) && /h\.ollama_model/.test(code),
    "app.js must set the badge text from the health check's real ollama_model value"
  );
});

check("feasible incumbents never show an optimal badge", () => {
  const pill = eval("(" + extractFunction("statusPill") + ")");
  assert.match(pill("optimal"), /status-ok/);
  assert.match(pill("feasible_not_proven_optimal"), /status-warn/);
  assert.match(pill("infeasible"), /status-crit/);
  assert.match(pill("validation_failed"), /status-crit/);
  assert.doesNotMatch(pill("solver_unavailable"), /status-ok/);
  assert.doesNotMatch(pill("<script>x</script>"), /<script>/);
});

check("answerFromRun refuses solver mutations and distinguishes relative risk rankings", () => {
  const fn = extractFunction("answerFromRun");
  assert.ok(fn.includes("cannot modify solver decisions"), "must explicitly refuse solver mutations");
  assert.ok(fn.includes("what happens if"), "must catch 'what happens if' as hypothetical");
  assert.ok(fn.includes("Top relative cancellation scores"), "must distinguish relative ranking from absolute threshold");
  assert.ok(fn.includes("Cancellation probability is an uncalibrated"), "must distinguish ML probability from solver decisions");
});

check("checkHealth distinguishes configured, reachable, and model available states", () => {
  const fn = extractFunction("checkHealth");
  assert.ok(fn.includes("ollama_reachable"), "must inspect ollama_reachable");
  assert.ok(fn.includes("ollama_model_available"), "must inspect ollama_model_available");
  assert.ok(fn.includes("model missing"), "must label missing model distinctly");
});

check("follow-ups require a single flight in the current chat", () => {
  const focus = eval("(" + extractFunction("singleFlight") + ")");
  const resolve = eval("(" + extractFunction("contextualQuestion") + ")");
  assert.strictEqual(focus("F001 and F002"), "");
  assert.strictEqual(resolve("What is its risk?", focus("F001 (60 min)")), "What is F001's risk?");
  assert.strictEqual(resolve("What is its risk?", ""), "What is its risk?");
  assert.strictEqual(resolve("Compare it to F002", "F001"), "Compare it to F002");
  assert.ok(code.includes("delete log.dataset.flight"));
});

check("hypotheticals route to the editor before any explanation request", () => {
  const scenario = eval("(" + extractFunction("scenarioQuestion") + ")");
  assert.ok(scenario("What if its delay doubles?"));
  assert.ok(!scenario("How exposed are we to a domino effect?"));
  const submit = extractFunction("handleAssistantSubmit");
  assert.ok(submit.indexOf("editor.open = true") >= 0);
  assert.ok(!submit.includes("execute("));
});

check("aircraft exposure sums operated legs and refuses missing evidence", () => {
  const exposure = eval("(" + extractFunction("aircraftExposure") + ")");
  const rows = [{flight_id:"F001", assigned_aircraft:"AC001"},
    {flight_id:"F002", assigned_aircraft:"AC001"}, {cancelled:true}];
  assert.ok(exposure(rows, [{id:"F001",delay:15},{id:"F002",delay:10}]).includes("25.0 min"));
  assert.ok(exposure(rows, []).includes("Incomplete"));
});

check("advisory routing keeps operational requests separate", () => {
  const route = eval("(" + extractFunction("advisoryIntent") + ")");
  assert.ok(route("should we need to shift to AWS due to Microsoft outage"));
  assert.ok(route("How should airlines communicate delays to passengers?"));
  assert.ok(route("What are the risks?", "Should we migrate?"));
  assert.ok(!route("What if the outage lasts another 120 minutes?"));
  assert.ok(!route("What is F001's delay probability?"));
  assert.ok(!route("Is AWS down right now?"));
});

check("attribute queries, cost analysis and assignment follow-ups", () => {
  const firstDelayValue = () => 60;
  const riskPercent = eval("(" + extractFunction("riskPercent") + ")");
  const fmtUsd = n => "$" + n;
  const resolve = eval("(" + extractFunction("contextualQuestion") + ")");
  const answer = eval("(" + extractFunction("answerFromRun") + ")");
  const run = {recovery_context:{}, pipeline_result:{status:"optimal",
    ml_predictions:{predictions:[{flight_id:"F001", delay_probability:0.17099, cancellation_probability:0.03026}]},
    recovery_decisions:{operated_flights:16, cancelled_flights:0, cancellations:[],
      aircraft_assignments:[{flight_id:"F001",assigned_aircraft:"AC001"}], delays_by_flight_by_scenario:{},
      cost_breakdown_usd:{total_objective:592.57, expected_delay_cost:458.49,
        expected_excess_penalty:134.08, cancellation_cost:0}}}};
  assert.strictEqual(answer(run,resolve("Which aircraft is assigned to it?", "F001")), "F001 is assigned to AC001.");
  const risk = answer(run, resolve("What is its cancellation probability?", "F001"));
  assert.ok(risk.includes("3.026%") && !risk.includes("AC001"));
  assert.ok(answer(run,"What is F001's delay probability?").includes("17.099%"));
  const why = answer(run,"Why did the optimizer operate all flights despite the disruption?");
  assert.ok(why.includes("minimum-cost") && why.includes("458.49") && why.includes("134.08"));
});

process.exit(failures === 0 ? 0 : 1);
