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

process.exit(failures === 0 ? 0 : 1);
