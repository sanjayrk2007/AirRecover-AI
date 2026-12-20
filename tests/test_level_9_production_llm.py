"""Focused tests for Level 9 production LLM integration."""
from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from src.assistant.llm_benchmark import OllamaInvocation
from src.assistant.llm_fact_verification import build_fact_catalog
from src.assistant.ollama_adapter import OllamaConfig
from src.assistant.recovery_context import build_recovery_context
from src.assistant.recovery_explanation import (
    _build_production_fixture,
    attach_llm_explanation,
    explain_recovery_result,
)


def _sample_optimal_result() -> dict[str, Any]:
    return {
        "status": "optimal",
        "message": "Solver found and independently validated a provably optimal recovery plan.",
        "failed_stage": None,
        "run_metadata": {"run_id": "test-run-001"},
        "ml_predictions": {
            "flights_scored": 2,
            "predictions": [
                {"flight_id": "FL101", "delay_probability": 0.4, "cancellation_probability": 0.05},
                {"flight_id": "FL102", "delay_probability": 0.1, "cancellation_probability": 0.05},
            ],
            "distinct_warnings": [],
        },
        "scenario_assumptions": {"scenario_count": 1},
        "solver_diagnostics": {
            "solver_status": "Optimal",
            "objective_usd": 1250.0,
            "solve_time_sec": 0.12,
        },
        "independent_validation": {
            "performed": True,
            "constraints_valid": True,
            "matches_within_tolerance": True,
            "solver_objective_usd": 1250.0,
            "independent_objective_usd": 1250.0,
        },
        "recovery_decisions": {
            "aircraft_assignments": [
                {
                    "flight_id": "FL101",
                    "original_aircraft": "AC1",
                    "assigned_aircraft": "AC2",
                    "reassigned": True,
                },
                {
                    "flight_id": "FL102",
                    "original_aircraft": "AC2",
                    "assigned_aircraft": "AC2",
                    "reassigned": False,
                },
            ],
            "cancellations": [],
            "scenario_delays": [],
            "objective_usd": 1250.0,
        },
        "llm_explanation": None,
    }


class _StubAdapter:
    def __init__(self, config: OllamaConfig, invocation: OllamaInvocation | Any) -> None:
        self.config = config
        self._invocation = invocation
        self.calls: int = 0

    def generate_explanation(self, system_prompt: str, user_prompt: str) -> OllamaInvocation:
        self.calls += 1
        if callable(self._invocation):
            return self._invocation(user_prompt)
        return self._invocation


def _make_invocation(raw_response: str, error: str | None = None) -> OllamaInvocation:
    return OllamaInvocation(
        model="qwen3.5:4b",
        endpoint="http://localhost:11434",
        status_code=200 if error is None else None,
        raw_response=raw_response,
        thinking_response=None,
        done_reason="stop" if error is None else None,
        response_json=None,
        total_latency_sec=0.42,
        prompt_eval_count=100,
        eval_count=50,
        total_duration_ns=None,
        load_duration_ns=None,
        prompt_eval_duration_ns=None,
        eval_duration_ns=None,
        error=error,
    )


def test_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIRRECOVER_LLM_ENABLED", raising=False)
    cfg = OllamaConfig.from_env()
    assert cfg.enabled is False

    result = _sample_optimal_result()
    adapter = _StubAdapter(OllamaConfig(enabled=False), _make_invocation("{}"))
    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 0


def test_from_env_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIRRECOVER_LLM_ENABLED", "true")
    monkeypatch.setenv("AIRRECOVER_OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("AIRRECOVER_OLLAMA_ENDPOINT", "http://127.0.0.1:11434")
    monkeypatch.setenv("AIRRECOVER_OLLAMA_TIMEOUT_SEC", "45.5")

    cfg = OllamaConfig.from_env()
    assert cfg.enabled is True
    assert cfg.model == "qwen3.5:4b"
    assert cfg.endpoint == "http://127.0.0.1:11434"
    assert cfg.timeout_sec == 45.5


def test_successful_explanation_and_immutability() -> None:
    result = _sample_optimal_result()
    snapshot = copy.deepcopy(result)

    def _respond_from_prompt(user_prompt: str) -> OllamaInvocation:
        import re
        match = re.search(r'"fact_id":\s*"([^"]+)"', user_prompt)
        assert match, "Expected fact_id in user_prompt"
        chosen_fact_id = match.group(1)
        model_payload = json.dumps({
            "status": "explanation",
            "summary": "The recovery plan is optimal and reassigns FL101 to AC2.",
            "claims": [
                {
                    "explanation": "",
                    "fact_ids": [chosen_fact_id],
                }
            ],
            "limitations": [],
            "unsupported_requests": [],
        })
        return _make_invocation(model_payload)

    cfg = OllamaConfig(enabled=True)
    adapter = _StubAdapter(cfg, _respond_from_prompt)

    updated = attach_llm_explanation(result, config=cfg, adapter=adapter)
    assert adapter.calls == 1
    assert updated["llm_explanation"] is not None
    assert updated["llm_explanation"]["status"] == "explanation"
    assert updated["llm_explanation"]["model"] == "qwen3.5:4b"
    assert updated["recovery_decisions"] == snapshot["recovery_decisions"]
    assert updated["solver_diagnostics"] == snapshot["solver_diagnostics"]
    assert updated["independent_validation"] == snapshot["independent_validation"]
    assert updated["status"] == snapshot["status"]
    assert result["llm_explanation"] is None


@pytest.mark.parametrize("bad_status", ["infeasible", "input_error", "validation_failed", "no_solution"])
def test_ineligible_pipeline_status_skips_llm(bad_status: str) -> None:
    result = _sample_optimal_result()
    result["status"] = bad_status
    result["recovery_decisions"] = None
    cfg = OllamaConfig(enabled=True)
    adapter = _StubAdapter(cfg, _make_invocation("{}"))

    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 0


def test_timeout_or_ollama_unavailable_falls_back_to_none() -> None:
    result = _sample_optimal_result()
    cfg = OllamaConfig(enabled=True)
    adapter = _StubAdapter(cfg, _make_invocation("", error="Read timed out"))

    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 1


def test_invalid_json_falls_back_to_none() -> None:
    result = _sample_optimal_result()
    cfg = OllamaConfig(enabled=True)
    adapter = _StubAdapter(cfg, _make_invocation("not valid json {"))

    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 1


def test_invalid_fact_selection_falls_back_to_none() -> None:
    result = _sample_optimal_result()
    cfg = OllamaConfig(enabled=True)
    bad_fact_payload = json.dumps({
        "status": "explanation",
        "summary": "Summary",
        "claims": [{"explanation": "Claim", "fact_ids": ["nonexistent-fact-id"]}],
        "limitations": [],
        "unsupported_requests": [],
    })
    adapter = _StubAdapter(cfg, _make_invocation(bad_fact_payload))

    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 1


def test_semantic_failure_abstained_status_falls_back_to_none() -> None:
    result = _sample_optimal_result()
    cfg = OllamaConfig(enabled=True)
    abstained_payload = json.dumps({
        "status": "abstained",
        "summary": "Cannot explain.",
        "claims": [],
        "limitations": ["Abstained"],
        "unsupported_requests": [],
    })
    adapter = _StubAdapter(cfg, _make_invocation(abstained_payload))

    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 1


def test_question_scopes_catalog_and_uses_delay_evidence():
    result = _sample_optimal_result()
    result["recovery_decisions"]["delays_by_flight_by_scenario"] = {
        "F001": {"nominal": {"delay_min": 42}},
        "F002": {"nominal": {"delay_min": 50}},
    }

    def respond(prompt):
        assert "Question: Delay for F001?" in prompt
        assert "Flight F001 has 42 minutes" in prompt
        assert "Flight F002 has" not in prompt
        return _make_invocation("invalid")

    adapter = _StubAdapter(OllamaConfig(enabled=True), respond)
    assert explain_recovery_result(result, adapter=adapter, question="Delay for F001?") is None
    assert adapter.calls == 1


def test_unknown_aircraft_and_flight_ids_in_summary_rejected():
    from src.assistant.recovery_explanation import _find_unknown_summary_ids

    context = {
        "flight_and_aircraft_identifiers": {
            "available": True,
            "value": {
                "aircraft_ids": ["AC001", "AC002", "AC003", "AC004"],
                "flight_ids": ["F001", "F002"],
            },
        }
    }
    assert _find_unknown_summary_ids("Four aircraft (AC001-AC04) operated.", context) == ["AC04"]
    assert _find_unknown_summary_ids("Four aircraft (AC001-AC004) operated.", context) == []
    assert _find_unknown_summary_ids("Flight F999 was delayed.", context) == ["F999"]
    assert _find_unknown_summary_ids("Flight F999 is outside this run.", context, question="Tell me about F999?") == []


def test_explain_recovery_result_rejects_malformed_aircraft_id_in_summary():
    import re
    result = _sample_optimal_result()
    cfg = OllamaConfig(enabled=True)

    def _respond_bad_ac_id(user_prompt: str) -> OllamaInvocation:
        match = re.search(r'"fact_id":\s*"([^"]+)"', user_prompt)
        assert match
        return _make_invocation(json.dumps({
            "status": "explanation",
            "summary": "Optimal plan using aircraft AC001-AC04 with zero cancellations.",
            "claims": [{"explanation": "Selected fact.", "fact_ids": [match.group(1)]}],
            "limitations": [],
            "unsupported_requests": [],
        }))

    adapter = _StubAdapter(cfg, _respond_bad_ac_id)
    assert explain_recovery_result(result, config=cfg, adapter=adapter) is None
    assert adapter.calls == 1


def test_live_adapter_contract_without_network(monkeypatch):
    from src.assistant.ollama_adapter import OllamaAdapter
    from src.assistant import llm_benchmark

    calls = []

    def post(url, json, **kwargs):
        calls.append(json)
        assert json["format"]["additionalProperties"] is False
        assert json["think"] is False
        assert "canonical_fact" not in json["prompt"]
        assert json["options"]["num_predict"] < 128
        line = next(x for x in json["prompt"].splitlines() if "No cancellations" in x)
        record = int(line.split(".")[0])

        class Reply:
            ok = True
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"response": '{"angle":"brief","records":[%d]}' % record,
                        "done": True, "done_reason": "stop"}

        return Reply()

    monkeypatch.setattr(llm_benchmark.requests, "post", post)
    adapter = OllamaAdapter(OllamaConfig(enabled=True))
    result = _sample_optimal_result()
    before = copy.deepcopy(result)
    answer = explain_recovery_result(result, adapter=adapter, question="Brief the CEO")
    assert answer and answer["claims"][0]["text"] == "No cancellations occurred."
    assert result == before and len(calls) == 1


@pytest.mark.parametrize("raw", [
    '{"angle":"watch","records":[0]}', '{"angle":"unsupported","records":[]}',
    '{"angle":"brief","records":[0,0]}', '{"angle":"brief","records":[-1]}',
    '{"angle":"brief","records":[true]}', '{"angle":"brief","records":[1]}',
    '{"angle":"brief","records":[0],"summary":"invented"}', 'invalid',
])
def test_unsafe_or_irrelevant_selections_fail_closed(raw):
    from src.assistant.briefing import expand_selection
    assert expand_selection(raw, [{"type": "cost", "fact_id": "fc-test"}], 3) is None
