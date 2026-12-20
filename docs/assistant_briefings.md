# Interactive recovery briefings

Apply against v0.9.0. Restart the API and reload the frontend. Existing LLM
enablement settings still apply. No new packages or model downloads are needed.

## What changed

For interpretation questions Qwen selects an angle and up to three records
(five for management summaries) from a numbered list in the current run.
A small JSON schema limits the response to those choices. The backend renders
bounded guidance and canonical evidence through the existing validator.
It checks membership and evidence integrity. Relevance still depends on Qwen.
There is no unrestricted generated narrative. Unknown angles, truncated output,
unsupported questions and invalid references fall back to recorded data.
The short list includes at most eight individual scenario delays and eight
assignments. Individual scenarios do not represent weighted expected delays.
The benchmark and disruption extraction retain their original output formats.

Only one unambiguous flight is remembered within a visible run. Changing
runs or reloading clears this reference. What-if questions open the editor,
preserving unfinished drafts. Check all fields before confirming. No alternative
objective or passenger impact is inferred. Aircraft totals sum displayed,
rounded delay minutes and may differ from rounding after aggregation.

## Verification

Run from the repository root with project dependencies installed.

    python -m pytest -q tests/test_level_9_production_llm.py
    node tests/frontend/test_frontend_integration_fixes.js

With local Ollama enabled, compare a manager briefing and a question about
knock-on effects. Verify that the evidence belongs to the selected run.
Enable INFO logging for src.assistant.recovery_explanation to inspect token
counts and elapsed seconds. Check for fallbacks separately. No speedup is
assumed. Ask for the longest expected delay, then ask for its cancellation
risk. Switch runs and ensure the earlier flight is no longer implied.
Ask what happens if the disruption lasts another hour and verify that no
solve occurs without preview and confirmation.

The included tests mock Ollama and exercise JavaScript helpers without a
browser. Live model quality, latency and interactive browser checks remain
local verification steps.

## General advice

Restart the API and reload the frontend together. In Auto, ask “Should we
shift to AWS due to a hypothetical Microsoft outage?” or “How can airlines
communicate delays to passengers?” For an unfamiliar phrasing choose
**Ask Qwen · general advice**. Switch back to Auto for flight details,
scenarios and plan analysis. General advice works without a selected run.

The local advice endpoint receives the question and up to one prior advisory
question. It has no solver tools, recovery payload, external lookup or live
incident feed. Changing runs clears the topic. Advice is qualitative and
unverified. Basic pattern filters reject numeric statements and some unsafe
claims, but cannot establish the accuracy of free text. Verify suggestions
before acting on them. Operational results still use the separate evidence
path. Test the disabled, offline and enabled states locally. No model speed
or quality claim follows from mocked tests.

Run python -m pytest tests/test_advisory.py tests/test_level_9_production_llm.py -q
and node tests/frontend/test_frontend_integration_fixes.js.
