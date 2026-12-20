# Operations console

[Start both servers](../README.md#quick-start) · [Open dashboard](http://127.0.0.1:4173) · [Check API health](http://127.0.0.1:8000/api/health)

## Try a DFW disruption

![Describe the event, edit assumptions and preview departures. Confirmation starts recovery. Cancelling returns to editing.](../docs/preview.svg)

1. Open **AI Operations Assistant** and expand **Create or edit a hypothetical disruption**.
2. Enter the values below, or use **Draft with local assistant** with Qwen enabled.
3. Click **Review and confirm**. Check that the preview lists F001. Cancel to edit or confirm to solve.
4. Compare the total in **Recovery Management** and **Analytics** for the same run.

> A major outage affects DFW departures for 120 minutes, causing a minimum departure delay of 60 minutes.

| Type | Severity | Origin | Flight IDs | Duration | Minimum delay |
|---|---|---|---|---:|---:|
| Outage | Major | DFW | Leave blank | 120 min | 60 min |

Type and severity label the scenario. The model applies a minimum departure delay and preserves larger delays. Both minute fields accept whole values from 1 to 1,440.

The scope combines departure airports and explicit flight IDs. The window starts at the earliest matching departure and excludes its end. Overlapping selections count once.

## Interpret the dashboard

| Signal | Meaning |
|---|---|
| Risk watch | Base ML estimates before preset adjustments. The 3% cancellation watch is a display heuristic for low-confidence scores. |
| Top five | Relative ranking even when every score falls below the watch threshold. |
| Plan delay | Expected departure minutes across scenarios. The UI rounds per flight. |
| Optimal | The solver established optimality under the modeled constraints. |
| Feasible | A usable plan exists. Optimality remains unproven. |
| Budget check failed | The solved cost exceeded the acceptance cap. Check the failed stage before interpreting feasibility. |

The schedule supplies UTC times and approximate route distance. Pooled demo medians fill missing historical features. Scenario weights summarize network-wide risk, limiting how well they capture correlated disruptions.

## Run history

The API keeps the latest result per preset, one custom slot and up to 64 recent run IDs in memory. Restarting the API clears this history. Refresh can restore a server snapshot, while the trend chart starts a new page session.

<details>
<summary>API routes and troubleshooting</summary>

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | API and Ollama status |
| GET | `/api/network` | Schedule and risk data |
| GET | `/api/recovery/scenarios` | Presets and latest snapshots |
| POST | `/api/assistant/propose` | Extract editable fields |
| POST | `/api/recovery/preview` | Validate scope and list departures |
| POST | `/api/recovery/run` | Solve a preset or a custom case with `confirmed: true` |
| POST | `/api/assistant/explain` | Retrieve evidence using a run ID and question |
| POST | `/api/assistant/advice` | Ask for general guidance |

Use a trusted local machine. Confirmation is a user review step. The map and charts use external libraries and map tiles. If you change the API port, match `AIRRECOVER_API_PORT` with the base URL in [config.js](config.js).

If scripts appear stale, check that port 4173 serves the current frontend directory and reload in a private window. For a busy port, identify its process with `lsof -nP -iTCP:4173 -sTCP:LISTEN`.

</details>
