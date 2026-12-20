# AI Operations Assistant

[Quick start](../README.md#quick-start) · [Try a custom disruption](../frontend/README.md#try-a-dfw-disruption)

**Use Auto for questions about your recovery plan.** Choose **Ask Qwen · general advice** for broader strategy questions. This setting sends every question to the advisory service, which sees only your question and up to one previous topic.

![Recorded facts answer direct questions. Qwen can select checked evidence for a briefing or provide unverified general guidance separately.](assistant.svg)

## Try these questions

| Ask | What to check |
|---|---|
| Which flight has the longest expected delay? | Compare the flight and minutes with Recovery Management. |
| What is its cancellation probability? | Auto can resolve a single flight from the preceding answer. Switching runs or refreshing clears that reference. |
| Why did the optimizer operate all flights? | Check the cost components and solver status. Pricing a specific alternative requires another solve. |
| What if the disruption lasts another hour? | Review the editor, update the duration and confirm the new assumptions. |
| How should airlines communicate delays? | General guidance can draw on Qwen's knowledge. Verify its recommendations separately. |

Advisory mode can produce plausible but unsupported explanations about a plan. Switch back to **Auto** before asking about the optimizer. The assistant has no live incident feed.

## Enable local Qwen

Manual scenarios and recorded answers work with the default API settings. For drafting, evidence selection and advice, start Ollama and run the following from the repository root with the virtual environment active. Stop any existing AirRecover API process first.

```bash
ollama pull qwen3.5:4b
AIRRECOVER_LLM_ENABLED=true python -m src.api.server
```

Check [API health](http://127.0.0.1:8000/api/health). Look for true values in `ollama_enabled`, `ollama_reachable` and `ollama_model_available`. Then reload the dashboard.

<details>
<summary>Evidence checks and focused tests</summary>

For selected-run interpretation, Qwen chooses up to three records, or five for briefings, from a shortlist including up to eight scenario delays and eight assignments. The backend checks references, renders recorded facts and falls back when selection fails. Relevance still depends on the model.

Run these checks from the repository root. The Python tests use simulated model replies. Exercise the prompts above in a browser to check live behavior.

```bash
python -m pytest -q tests/test_api_server.py tests/test_advisory.py tests/test_level_9_production_llm.py
node tests/frontend/test_frontend_integration_fixes.js
```

</details>
