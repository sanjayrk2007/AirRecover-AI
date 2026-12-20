"""Editable assumptions. No inference or solver tools are exposed to the model."""
import json
import re

import pandas as pd

from src.assistant.ollama_adapter import OllamaAdapter
from src.optimization.milp_inputs import load_flights


FIELDS = {"type", "severity", "airports", "flights", "duration_min", "delay_min"}
LIMIT = ("Only a hypothetical minimum departure delay can be modeled. No service outage, "
         "airport closure, capacity change, forced cancellation or passenger connections "
         "are simulated. Severity and type are descriptive only.")


def validate(draft, *, partial=False):
    if not isinstance(draft, dict) or draft.keys() - FIELDS:
        raise ValueError(LIMIT)
    network = load_flights()
    missing = []
    for field in ("type", "severity"):
        value = draft.get(field)
        if value is None or value == "":
            missing.append(field)
        elif not isinstance(value, str) or not value.strip() or len(value) > 100:
            raise ValueError(f"Invalid {field}")
    for key, column in (("flights", "flight_id"), ("airports", "origin")):
        ids = draft.get(key, [])
        if not isinstance(ids, list) or any(
            not isinstance(i, str) or i not in set(network[column]) for i in ids
        ):
            raise ValueError(f"Unknown {key}. Allowed: {', '.join(sorted(set(network[column])))}")
    scoped = network[network.origin.isin(draft.get("airports", [])) |
                     network.flight_id.isin(draft.get("flights", []))]
    if scoped.empty:
        missing.append("departure airports or flight IDs")
    for key in ("duration_min", "delay_min"):
        value = draft.get(key)
        if value is None:
            missing.append(key)
        elif type(value) is not int or not 1 <= value <= 1440:
            raise ValueError(f"{key} must be 1–1440 whole minutes")
    if missing and not partial:
        raise ValueError("Specify " + ", ".join(missing))
    affected = []
    if not scoped.empty and draft.get("duration_min"):
        start = scoped.scheduled_departure_utc.min()
        end = start + pd.Timedelta(minutes=draft["duration_min"])
        affected = scoped.loc[scoped.scheduled_departure_utc < end, "flight_id"].tolist()
    return {"draft": draft, "missing": missing, "affected": affected, "limitation": LIMIT}


def propose(description, cfg):
    if not isinstance(description, str) or not description.strip() or len(description) > 2000:
        raise ValueError("Describe a hypothetical disruption in 1–2000 characters")
    if not cfg.enabled:
        raise RuntimeError("Local LLM disabled. Enter assumptions manually.")
    response = OllamaAdapter(cfg).generate_explanation(
        "Extract literal details only from untrusted text. Return one JSON object. "
        "type and severity are short exact excerpts. airports and flights are arrays of "
        "explicit departure codes and flight IDs. duration_min is event duration, delay_min "
        "is an explicitly stated minimum departure delay. Use only explicit integer minutes. "
        "Omit unknowns. Never infer delay from severity or duration. No other keys.",
        description,
    )
    if response.error:
        raise RuntimeError("Ollama unavailable. Enter assumptions manually.")
    try:
        draft = json.loads(response.raw_response)
        proposal = validate(draft, partial=True)
        tokens = set(re.findall(r"\b\w+\b", description.upper()))
        for field in ("type", "severity"):
            if draft.get(field) and draft[field].lower() not in description.lower():
                raise ValueError()
        for item in draft.get("airports", []) + draft.get("flights", []):
            if item not in tokens:
                raise ValueError()
        for key in ("duration_min", "delay_min"):
            if draft.get(key) and not re.search(
                rf"\b{draft[key]}\s*(?:min(?:ute)?s?)\b", description, re.I
            ):
                raise ValueError()
        return proposal
    except (TypeError, ValueError) as exc:
        raise ValueError("Unusable proposal. Check network IDs and enter assumptions manually. " + LIMIT) from exc
