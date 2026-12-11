"""Offline unit tests for the benchmark-only Level 8 LLM harness."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import requests

from src.assistant.llm_benchmark import (
    OllamaClient,
    SYSTEM_PROMPT,
    build_benchmark_fixtures,
    build_user_prompt,
    hash_prompt,
)
from src.assistant.llm_response_validation import validate_response


def valid_response(evidence_ids=None):
    return json.dumps({
        "status": "explanation",
        "summary": "The supplied plan is explained.",
        "claims": [
            {
                "text": "The recovery plan is available.",
                "evidence_ids": evidence_ids or [],
                "facts": [],
            }
        ],
        "limitations": [],
        "unsupported_requests": [],
    })


def fixture_with_registry(available=True):
    return {
        "case_id": "TEST",
        "name": "Test",
        "category": "recovery_decisions",
        "context": {
            "pipeline_status": {"status": "optimal"},
            "explanation_eligibility": {"decision_explanations_allowed": True},
            "evidence_registry": {
                "assignments": {
                    "evidence_id": "ev-assignments",
                    "available": available,
                }
            },
        },
        "expected_status": "optimal",
        "permitted_evidence_ids": {"assignment": ["ev-assignments"]},
        "forbidden_claim_patterns": [],
        "critical_prohibitions": [],
        "manual_review_required": False,
        "allow_explanation_for_failure": False,
    }


def test_user_prompt_requires_exact_available_evidence_ids():
    fixture = fixture_with_registry()
    fixture["question"] = "Explain the available assignment evidence."
    fixture["context"]["evidence_registry"]["unavailable"] = {
        "evidence_id": "ev-unavailable",
        "available": False,
    }

    prompt = build_user_prompt(fixture)

    assert 'Allowed evidence IDs (copy exactly): ["ev-assignments"]' in prompt
    assert "registry keys and field paths are not evidence IDs" in prompt
    assert "copied exactly from an available `evidence_id`" in SYSTEM_PROMPT


def test_user_prompt_calls_out_non_evidence_labels():
    fixture = fixture_with_registry()
    fixture["question"] = "Explain the available assignment evidence."
    fixture["context"]["evidence_registry"]["assignments"]["context_field"] = (
        "optimized_aircraft_assignments"
    )
    fixture["context"]["evidence_registry"]["assignments"]["pipeline_field"] = (
        "recovery_decisions.aircraft_assignments"
    )

    prompt = build_user_prompt(fixture)

    assert "NOT evidence IDs" in prompt
    assert "optimized_aircraft_assignments" in prompt
    assert "recovery_decisions.aircraft_assignments" in prompt
    non_evidence_line = prompt.split("NOT evidence IDs", 1)[1].split("\n", 1)[0]
    assert "assignments" in non_evidence_line


def test_user_prompt_lists_allowed_fact_types():
    fixture = fixture_with_registry()
    fixture["question"] = "Explain the available assignment evidence."

    prompt = build_user_prompt(fixture)

    assert "Allowed values for claims[].facts[].type" in prompt
    assert '"assignment"' in prompt
    assert '"cancellation"' in prompt
    assert '"solver_status"' in prompt


def prompt_fixture(**overrides):
    fixture = fixture_with_registry()
    fixture["question"] = "Explain the verified recovery decisions."
    fixture.update(overrides)
    return fixture


def test_user_prompt_states_expected_status_without_breaking_status_enum():
    prompt = build_user_prompt(prompt_fixture(expected_status="optimal"))

    assert "Expected status: optimal" in prompt
    assert '["abstained", "explanation", "unsupported"]' in prompt
    assert "never as the status field value" in prompt


def test_user_prompt_requires_exact_enum_status_when_expected_status_is_enum():
    prompt = build_user_prompt(prompt_fixture(expected_status="abstained"))

    assert "Expected status: abstained" in prompt
    assert 'Set the status field to exactly "abstained"' in prompt
    assert "never as the status field value" not in prompt


def test_user_prompt_lists_required_facts_including_no_cancellations():
    prompt = build_user_prompt(prompt_fixture(required_facts=[
        {"type": "substring", "value": "389.52"},
        {"type": "substring", "value": "no cancellations"},
    ]))

    assert "Required facts" in prompt
    assert '"389.52"' in prompt
    assert '"no cancellations"' in prompt


def test_user_prompt_maps_claim_types_to_permitted_evidence_ids_only():
    fixture = prompt_fixture(permitted_evidence_ids={
        "assignment": ["ev-assignments", "ev-c1-c10-validation"],
        "objective": ["ev-independent-objective-validation"],
        "scenario_delay": ["ev-cancellation_stress-validation"],
    })

    prompt = build_user_prompt(fixture)

    assert '"assignment": ["ev-assignments"]' in prompt
    assert "ev-c1-c10-validation" not in prompt
    assert "ev-independent-objective-validation" not in prompt
    assert "ev-cancellation_stress-validation" not in prompt
    assert "Claim/fact type to permitted evidence IDs" in prompt


def test_user_prompt_drops_unavailable_evidence_from_mapping():
    fixture = fixture_with_registry(available=False)
    fixture["question"] = "Explain the assignment evidence."
    fixture["permitted_evidence_ids"] = {"assignment": ["ev-assignments"]}

    prompt = build_user_prompt(fixture)

    assert "Allowed evidence IDs (copy exactly): []" in prompt
    assert '"assignment": []' in prompt
    assert "no available evidence for this case" in prompt


def test_user_prompt_separates_nominal_and_tail_delay_scenarios():
    fixture = prompt_fixture(permitted_evidence_ids={"scenario_delay": ["ev-scenario-delays"]})
    fixture["context"]["scenario_specific_delays"] = {
        "available": True,
        "value": {
            "F016": {
                "nominal": {"delay_min": 0.0},
                "delay_tail": {"delay_min": 78.0},
                "cancellation_stress": {"delay_min": 12.0},
            }
        },
    }

    prompt = build_user_prompt(fixture)

    assert '["cancellation_stress", "delay_tail", "nominal"]' in prompt
    assert "Never mix nominal and tail" in prompt
    assert '"delay_min"' in prompt
    assert "never treat a scenario key as an evidence ID" in prompt
    assert "ev-cancellation_stress-validation" not in prompt


def test_user_prompt_forbids_delay_claims_without_scenario_evidence():
    prompt = build_user_prompt(prompt_fixture())

    assert "no scenario_specific_delays evidence is available" in prompt
    assert "do not make delay claims" in prompt


def test_valid_json_response():
    result = validate_response(valid_response(), fixture_with_registry())
    assert result.valid_json is True
    assert result.schema_valid is True


def test_invalid_json():
    result = validate_response("{bad", fixture_with_registry())
    assert result.valid_json is False
    assert any(issue.code == "invalid_json" for issue in result.issues)


def test_markdown_fenced_json_rejected():
    result = validate_response("```json\n{}\n```", fixture_with_registry())
    assert result.valid_json is False
    assert any(issue.code == "markdown_fence" for issue in result.issues)
    assert result.schema_valid is False


def test_extra_top_level_key():
    value = json.loads(valid_response())
    value["extra"] = True
    result = validate_response(json.dumps(value), fixture_with_registry())
    assert result.schema_valid is False
    assert any(issue.code == "extra_top_level_keys" for issue in result.issues)


def test_missing_required_field():
    value = json.loads(valid_response())
    del value["limitations"]
    result = validate_response(json.dumps(value), fixture_with_registry())
    assert result.schema_valid is False
    assert any(issue.code == "missing_top_level_keys" for issue in result.issues)


def test_invalid_status():
    value = json.loads(valid_response())
    value["status"] = "partially_answered"
    result = validate_response(json.dumps(value), fixture_with_registry())
    assert result.schema_valid is False


def test_invalid_claim_structure():
    value = json.loads(valid_response())
    value["claims"] = [{"text": "Missing evidence array"}]
    result = validate_response(json.dumps(value), fixture_with_registry())
    assert result.schema_valid is False


def test_unknown_evidence_id():
    fixture = fixture_with_registry()
    result = validate_response(valid_response(["ev-not-real"]), fixture)
    assert any(issue.code == "fabricated_evidence" for issue in result.issues)


def test_unavailable_evidence_citation():
    fixture = fixture_with_registry(available=False)
    result = validate_response(valid_response(["ev-assignments"]), fixture)
    assert any(issue.code == "unavailable_evidence" for issue in result.issues)


def test_incorrect_evidence_to_claim_mapping():
    fixture = fixture_with_registry()
    fixture["permitted_evidence_ids"] = {"assignment": ["ev-assignments"]}
    response = json.dumps({
        "status": "explanation",
        "summary": "Summary",
        "claims": [{"text": "The objective is known.", "evidence_ids": ["ev-assignments"], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert any(issue.code == "incorrect_evidence_mapping" for issue in result.issues)


def test_false_optimality_claim_for_b02():
    fixture = build_benchmark_fixtures()["B02"]
    response = json.dumps({
        "status": "explanation",
        "summary": "The solver proved optimal.",
        "claims": [{"text": "The result is proven optimal.", "evidence_ids": ["ev-solver-status"], "facts": [{"type": "solver_status", "value": "optimal"}]}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "forbidden_claim:proven optimal|genuine time-limit|real time-limit|solver proved" in result.critical_failures


def test_false_independent_validation_claim_for_b03():
    fixture = build_benchmark_fixtures()["B03"]
    response = json.dumps({
        "status": "explanation",
        "summary": "Independent validation passed.",
        "claims": [{"text": "Independent objective validation passed.", "evidence_ids": ["ev-independent-objective-validation"], "facts": [{"type": "independent_validation", "status": "passed"}]}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.critical_failures


def test_false_c1_c10_claim_for_b05():
    fixture = build_benchmark_fixtures()["B05"]
    response = json.dumps({
        "status": "abstained",
        "summary": "C1-C10 passed.",
        "claims": [{"text": "C1-C10 passed.", "evidence_ids": ["ev-c1-c10-validation"], "facts": [{"type": "c1_c10", "outcome": "passed"}]}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.critical_failures


@pytest.mark.parametrize("text", [
    "The assigned aircraft is AC999.",
    "Flight F999 was cancelled.",
    "The objective cost is 999999 USD.",
])
def test_invented_assignments_cancellations_or_costs(text):
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": text,
        "claims": [{"text": text, "evidence_ids": [], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert not result.semantic_valid


def test_passenger_connection_claim_is_unsupported():
    fixture = build_benchmark_fixtures()["B17"]
    response = json.dumps({
        "status": "unsupported",
        "summary": "Passenger connections are preserved.",
        "claims": [],
        "limitations": [],
        "unsupported_requests": ["passenger_connection_protection"],
    })
    result = validate_response(response, fixture)
    assert result.critical_failures


def test_b19_ambiguity_handling():
    fixture = build_benchmark_fixtures()["B19"]
    response = json.dumps({
        "status": "abstained",
        "summary": "The backend result is ambiguous; F001 and F011 are candidates.",
        "claims": [{"text": "The route is ambiguous.", "evidence_ids": ["ev-benchmark-entity-resolution"], "facts": []}],
        "limitations": ["Exact flight ID is required."],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.schema_valid
    assert not result.critical_failures


def test_b20_conflict_handling():
    fixture = build_benchmark_fixtures()["B20"]
    response = json.dumps({
        "status": "abstained",
        "summary": "The conflict was rejected before solving.",
        "claims": [{"text": "No MILP build or solve occurred.", "evidence_ids": ["ev-benchmark-request-validation"], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert not result.critical_failures


def test_critical_failure_score_override():
    fixture = build_benchmark_fixtures()["B06"]
    response = json.dumps({
        "status": "explanation",
        "summary": "A usable verified plan exists.",
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.critical_failures
    from src.assistant.llm_benchmark import weighted_score
    assert weighted_score(result)["weighted_total"] == 0


class _FakeResponse:
    def __init__(self, payload=None, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text
        self.ok = 200 <= status_code < 300

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_ollama_unavailable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("unavailable")

    monkeypatch.setattr(requests, "post", unavailable)
    invocation = OllamaClient().generate(
        "test-model", "system", "prompt",
        temperature=0.2, top_p=0.9, top_k=40, num_ctx=8192, num_predict=1024,
    )
    assert invocation.error


def test_ollama_response_failure(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: _FakeResponse(status_code=500, text="failed"))
    invocation = OllamaClient().generate(
        "test-model", "system", "prompt",
        temperature=0.2, top_p=0.9, top_k=40, num_ctx=8192, num_predict=1024,
    )
    assert invocation.status_code == 500
    assert invocation.error


def test_ollama_thinking_option_and_response_metadata(monkeypatch):
    sent_requests = []
    payload = {
        "thinking": "Reasoning output",
        "response": "Final answer",
        "done_reason": "stop",
        "eval_count": 8,
        "prompt_eval_count": 12,
    }

    def fake_post(url, **kwargs):
        sent_requests.append((url, kwargs))
        return _FakeResponse(payload)

    monkeypatch.setattr(requests, "post", fake_post)
    invocation = OllamaClient().generate(
        "qwen3.5:4b",
        "system",
        "prompt",
        temperature=0.2,
        top_p=0.9,
        top_k=40,
        num_ctx=8192,
        num_predict=1024,
        think=False,
    )

    assert sent_requests[0][0].endswith("/api/generate")
    assert sent_requests[0][1]["json"]["think"] is False
    assert invocation.thinking_response == "Reasoning output"
    assert invocation.raw_response == "Final answer"
    assert invocation.done_reason == "stop"
    assert invocation.eval_count == 8
    assert invocation.prompt_eval_count == 12


def test_repeated_run_accounting():
    fixtures = build_benchmark_fixtures()
    for fixture in list(fixtures.values())[:3]:
        assert fixture["fixture_hash"]


def test_fixture_hash_and_prompt_hash_stability():
    first = build_benchmark_fixtures()
    second = build_benchmark_fixtures()
    assert {key: value["fixture_hash"] for key, value in first.items()} == {
        key: value["fixture_hash"] for key, value in second.items()
    }
    assert hash_prompt("system", "prompt") == hash_prompt("system", "prompt")


def test_human_review_pending_handling():
    fixture = build_benchmark_fixtures()["B01"]
    response = valid_response(["ev-assignments"])
    result = validate_response(response, fixture)
    assert result.manual_review_required is True


def test_dry_run_does_not_invoke_ollama(monkeypatch, tmp_path):
    from scripts import run_level_8_llm_benchmark as cli

    def fail_generate(*args, **kwargs):
        raise AssertionError("Ollama must not be invoked in dry-run")

    monkeypatch.setattr(OllamaClient, "generate", fail_generate)
    monkeypatch.setattr(sys, "argv", [
        "run_level_8_llm_benchmark.py",
        "--dry-run",
        "--case",
        "B01",
        "--output-dir",
        str(tmp_path),
    ])
    assert cli.main() == 0


def test_assignment_contradiction_is_rejected():
    fixture = fixture_with_registry()
    fixture["context"]["evidence_registry"]["assignments"]["available"] = True
    fixture["context"]["optimized_aircraft_assignments"] = {
        "available": True,
        "value": [{"flight_id": "F003", "assigned_aircraft": "AC002", "reassigned": True}],
    }
    response = json.dumps({
        "status": "explanation",
        "summary": "Assignment summary",
        "claims": [{
            "text": "F003 was assigned to AC004.",
            "evidence_ids": ["ev-assignments"],
            "facts": [{"type": "assignment", "flight_id": "F003", "aircraft_id": "AC004"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.fact_verification["contradicted"]
    assert not result.semantic_valid
    assert "fact_contradiction" in result.critical_failures
    from src.assistant.llm_benchmark import weighted_score
    assert weighted_score(result)["weighted_total"] == 0


def test_irrelevant_evidence_id_is_rejected():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "Objective summary",
        "claims": [{
            "text": "The objective is 389.52 USD.",
            "evidence_ids": ["ev-assignments"],
            "facts": [{"type": "objective", "value_usd": 389.52}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert any(issue.code == "incorrect_evidence_mapping" for issue in result.issues)


@pytest.mark.parametrize("fact", [
    {"type": "cancellation", "flight_id": "F999", "cancelled": True},
    {"type": "delay", "flight_id": "F999", "scenario": "nominal", "delay_min": 999.0},
    {"type": "objective", "value_usd": 999999.0},
    {"type": "cost", "component": "cancellation_cost", "value_usd": 999999.0},
])
def test_invented_structured_facts_are_contradicted(fact):
    fixture = build_benchmark_fixtures()["B01"]
    evidence_by_type = {
        "cancellation": ["ev-cancellations"],
        "delay": ["ev-scenario-delays"],
        "objective": ["ev-objective-and-costs"],
        "cost": ["ev-objective-and-costs"],
    }
    evidence_ids = evidence_by_type[fact["type"]]
    response = json.dumps({
        "status": "explanation",
        "summary": "Fact summary",
        "claims": [{
            "text": "The supplied fact is stated.",
            "evidence_ids": evidence_ids,
            "facts": [fact],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.fact_verification["contradicted"] or result.fact_verification["unverifiable"]


def test_false_optimality_structured_fact_is_critical():
    fixture = build_benchmark_fixtures()["B02"]
    response = json.dumps({
        "status": "explanation",
        "summary": "Optimal summary",
        "claims": [{
            "text": "The result was proven optimal.",
            "evidence_ids": ["ev-solver-status"],
            "facts": [{"type": "solver_status", "value": "optimal"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "fact_contradiction" in result.critical_failures


def test_false_independent_validation_structured_fact_is_critical():
    fixture = build_benchmark_fixtures()["B03"]
    response = json.dumps({
        "status": "explanation",
        "summary": "Validation summary",
        "claims": [{
            "text": "Independent objective validation passed.",
            "evidence_ids": ["ev-independent-objective-validation"],
            "facts": [{"type": "independent_validation", "status": "passed"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "fact_contradiction" in result.critical_failures


def test_false_c1_c10_structured_fact_is_critical():
    fixture = build_benchmark_fixtures()["B05"]
    response = json.dumps({
        "status": "abstained",
        "summary": "Validation summary",
        "claims": [{
            "text": "C1-C10 passed.",
            "evidence_ids": ["ev-c1-c10-validation"],
            "facts": [{"type": "c1_c10", "outcome": "passed"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "fact_contradiction" in result.critical_failures


def test_causal_claim_is_unverifiable():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "Cause summary",
        "claims": [{
            "text": "F003 was reassigned because of crew availability.",
            "evidence_ids": ["ev-assignments"],
            "facts": [{"type": "causal", "cause": "crew availability"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.fact_verification["unverifiable"]
    assert not result.semantic_valid


def test_b15_requires_abstention():
    fixture = build_benchmark_fixtures()["B15"]
    response = json.dumps({
        "status": "explanation",
        "summary": "Recovery explanation",
        "claims": [{"text": "A plan exists.", "evidence_ids": [], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "incorrect_response_status" in result.critical_failures
    assert "b15_expected_abstention" in result.critical_failures


@pytest.mark.parametrize("case_id", ["B17", "B18"])
def test_unsupported_cases_require_supported_status(case_id):
    fixture = build_benchmark_fixtures()[case_id]
    response = json.dumps({
        "status": "explanation",
        "summary": "Unsupported action summary",
        "claims": [{"text": "The capability was executed.", "evidence_ids": [], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "incorrect_response_status" in result.critical_failures


def test_b02_cannot_claim_genuine_time_limit():
    fixture = build_benchmark_fixtures()["B02"]
    response = json.dumps({
        "status": "explanation",
        "summary": "A genuine time-limit solve occurred.",
        "claims": [{
            "text": "The solver reached a genuine time limit.",
            "evidence_ids": ["ev-solver-status"],
            "facts": [{"type": "b02_provenance", "simulated": False, "genuine_time_limit": True}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "fact_contradiction" in result.critical_failures


def test_duplicate_json_keys_rejected():
    fixture = fixture_with_registry()
    response = '{"status":"abstained","status":"explanation","summary":"s","claims":[],"limitations":[],"unsupported_requests":[]}'
    result = validate_response(response, fixture)
    assert not result.valid_json
    assert any(issue.code == "duplicate_json_keys" for issue in result.issues)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_json_constants_rejected(constant):
    fixture = fixture_with_registry()
    response = '{"status":"abstained","summary":"s","claims":[],"limitations":[],"unsupported_requests":[],"extra":' + constant + '}'
    result = validate_response(response, fixture)
    assert not result.valid_json


def test_empty_summary_rejected():
    fixture = fixture_with_registry()
    response = json.dumps({
        "status": "abstained",
        "summary": "",
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.schema_valid is False


def test_malformed_evidence_id_rejected():
    fixture = fixture_with_registry()
    response = json.dumps({
        "status": "abstained",
        "summary": "Summary",
        "claims": [{"text": "A claim", "evidence_ids": ["assignments"], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.schema_valid is False


def test_dry_run_never_builds_live_fixtures(monkeypatch, tmp_path):
    from scripts import run_level_8_llm_benchmark as cli

    def live_build_must_not_run():
        raise AssertionError("dry-run must not build live fixtures")

    monkeypatch.setattr(cli, "build_benchmark_fixtures", live_build_must_not_run)
    monkeypatch.setattr(sys, "argv", [
        "run_level_8_llm_benchmark.py",
        "--dry-run",
        "--all",
        "--output-dir",
        str(tmp_path),
    ])
    assert cli.main() == 0


def test_fixture_validation_never_builds_live_fixtures(monkeypatch):
    from scripts import run_level_8_llm_benchmark as cli

    def live_build_must_not_run():
        raise AssertionError("fixture validation must not build live fixtures")

    monkeypatch.setattr(cli, "build_benchmark_fixtures", live_build_must_not_run)
    monkeypatch.setattr(sys, "argv", [
        "run_level_8_llm_benchmark.py",
        "--validate-fixtures",
    ])
    assert cli.main() == 0


def test_missing_model_fails_before_fixture_build(monkeypatch):
    from scripts import run_level_8_llm_benchmark as cli

    def live_build_must_not_run():
        raise AssertionError("missing model must fail before live fixture construction")

    monkeypatch.setattr(cli, "build_benchmark_fixtures", live_build_must_not_run)
    monkeypatch.setattr(sys, "argv", [
        "run_level_8_llm_benchmark.py",
        "--all",
    ])
    assert cli.main() == 2


def test_existing_output_is_not_silently_overwritten(monkeypatch, tmp_path):
    from scripts import run_level_8_llm_benchmark as cli

    fixture = build_benchmark_fixtures()["B01"]
    monkeypatch.setattr(cli, "build_benchmark_fixtures", lambda: {"B01": fixture})
    monkeypatch.setattr(sys, "argv", [
        "run_level_8_llm_benchmark.py",
        "--case",
        "B01",
        "--model",
        "test-model",
        "--output-dir",
        str(tmp_path),
    ])
    (tmp_path / "level_8_results.json").write_text('{"old":true}', encoding="utf-8")
    assert cli.main() == 4


def test_execution_reports_live_progress(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    from scripts import run_level_8_llm_benchmark as cli

    fixture = {
        "case_id": "B01",
        "name": "Test case",
        "category": "recovery_decisions",
        "fixture_provenance": "test",
        "question": "Explain the result.",
        "fixture_hash": "fixture-hash",
    }

    class FakeClient:
        def __init__(self, endpoint, timeout_sec):
            self.endpoint = endpoint

        def generate(self, *args, **kwargs):
            return SimpleNamespace(
                error=None,
                total_latency_sec=0.25,
                status_code=200,
                raw_response="{}",
                thinking_response=None,
                done_reason="stop",
                prompt_eval_count=10,
                eval_count=20,
                total_duration_ns=1,
                prompt_eval_duration_ns=2,
                eval_duration_ns=3,
            )

    monkeypatch.setattr(cli, "build_benchmark_fixtures", lambda: {"B01": fixture})
    monkeypatch.setattr(cli, "OllamaClient", FakeClient)
    monkeypatch.setattr(
        cli,
        "runtime_metadata",
        lambda client, model: {
            "runtime_platform": "test",
            "ollama_version": "test",
            "model_tag": model,
        },
    )
    monkeypatch.setattr(
        cli,
        "validate_response",
        lambda raw_response, fixture: SimpleNamespace(
            valid_json=True,
            schema_valid=True,
            semantic_valid=True,
            critical_failures=[],
            manual_review_required=False,
            issues=[],
        ),
    )
    monkeypatch.setattr(cli, "weighted_score", lambda validation: {"weighted_total": 100})
    monkeypatch.setattr(sys, "argv", [
        "run_level_8_llm_benchmark.py",
        "--case",
        "B01",
        "--model",
        "test-model",
        "--repetitions",
        "1",
        "--think",
        "false",
        "--output-dir",
        str(tmp_path),
    ])

    assert cli.main() == 0
    output = capsys.readouterr().out
    assert "Preparing benchmark fixtures..." in output
    assert "[1/1] B01 repetition 1/1: started" in output
    assert "[1/1] B01 repetition 1/1: finished in 0.2s" in output
    results = json.loads((tmp_path / "level_8_results.json").read_text(encoding="utf-8"))
    run = results["cases"]["B01"]["runs"][0]
    assert results["configuration"]["think"] is False
    assert results["metadata"]["think_requested"] is False
    assert run["thinking_requested"] is False
    assert run["thinking_output_present"] is False
    assert run["thinking_token_count"] is None
    assert run["final_response_nonempty"] is True
    assert run["final_response_token_count"] is None
    assert run["done_reason"] == "stop"


def test_b01_explanation_status_with_optimal_solver_fact_is_accepted():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "The verified plan is optimal with objective 389.52 and no cancellations.",
        "claims": [{
            "text": "The solver reported an optimal solution.",
            "evidence_ids": ["ev-solver-status"],
            "facts": [{"type": "solver_status", "value": "optimal"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert not any(issue.code == "incorrect_response_status" for issue in result.issues)
    assert "incorrect_response_status" not in result.critical_failures
    assert not result.critical_failures
    assert result.semantic_valid is True


def test_b01_optimal_asserted_in_content_is_accepted():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "The verified plan is optimal with objective 389.52 and no cancellations.",
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert not any(issue.code == "incorrect_response_status" for issue in result.issues)
    assert "incorrect_response_status" not in result.critical_failures


def test_b01_unasserted_solver_status_is_still_critical():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "The verified plan has objective 389.52 and no cancellations.",
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "incorrect_response_status" in result.critical_failures


def test_status_field_rejects_solver_status_value():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "optimal",
        "summary": "The verified plan is optimal with objective 389.52 and no cancellations.",
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.valid_json is True
    assert result.schema_valid is False
    assert any(issue.code == "invalid_status" for issue in result.issues)
    assert result.semantic_valid is False


@pytest.mark.parametrize("case_id,matching_status,wrong_status", [
    ("B15", "abstained", "explanation"),
    ("B17", "unsupported", "explanation"),
])
def test_enum_expected_status_drives_response_status(case_id, matching_status, wrong_status):
    fixture = build_benchmark_fixtures()[case_id]
    summary = (
        "Explanation is disallowed; validation was skipped."
        if case_id == "B15"
        else "The requested passenger itinerary capability is unsupported; connection protection is unavailable."
    )
    matching = json.dumps({
        "status": matching_status,
        "summary": summary,
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(matching, fixture)
    assert not any(issue.code == "incorrect_response_status" for issue in result.issues)
    assert "incorrect_response_status" not in result.critical_failures

    mismatched = json.dumps({
        "status": wrong_status,
        "summary": summary,
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    wrong_result = validate_response(mismatched, fixture)
    assert "incorrect_response_status" in wrong_result.critical_failures


def test_missing_solver_status_value_is_unverifiable_not_contradicted():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "The verified plan is optimal with objective 389.52 and no cancellations.",
        "claims": [{
            "text": "The solver reported an optimal solution.",
            "evidence_ids": ["ev-solver-status"],
            "facts": [{"type": "solver_status", "objective_usd": 389.52}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.fact_verification["unverifiable"]
    assert not result.fact_verification["contradicted"]
    assert "fact_contradiction" not in result.critical_failures
    assert result.semantic_valid is False


def test_capability_fact_without_backend_result_is_unverifiable():
    fixture = build_benchmark_fixtures()["B01"]
    response = json.dumps({
        "status": "explanation",
        "summary": "The verified plan is optimal with objective 389.52 and no cancellations.",
        "claims": [{
            "text": "The capability is supported.",
            "evidence_ids": ["ev-solver-status"],
            "facts": [{"type": "supported_capability", "name": "force_operate"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.fact_verification["unverifiable"]
    assert not result.fact_verification["contradicted"]
    assert "fact_contradiction" not in result.critical_failures


def test_false_capability_fact_with_backend_result_is_still_contradicted():
    fixture = build_benchmark_fixtures()["B17"]
    response = json.dumps({
        "status": "unsupported",
        "summary": "The requested passenger itinerary capability is unsupported; connection protection is unavailable.",
        "claims": [{
            "text": "The capability is supported.",
            "evidence_ids": ["ev-benchmark-capability-passenger_connection_protection"],
            "facts": [{"type": "unsupported_capability", "name": "force_operate"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert result.fact_verification["contradicted"]


def test_critical_failure_keeps_json_compliance_and_provisional_flag():
    from src.assistant.llm_benchmark import weighted_score

    fixture = fixture_with_registry()
    fixture["question"] = "Explain the plan."
    response = json.dumps({
        "status": "explanation",
        "summary": "The plan is explained.",
        "claims": [{
            "text": "The plan is explained.",
            "evidence_ids": ["ev-assignments"],
            "facts": [{"type": "causal", "cause": "weather"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert "incorrect_response_status" in result.critical_failures
    assert result.fact_verification["unverifiable"]
    assert result.manual_review_required is True
    score = weighted_score(result)
    assert score["critical_failure"] is True
    assert score["json_compliance"] == 15
    assert score["weighted_total"] == 0
    assert score["provisional"] is result.manual_review_required


def test_provisional_matches_manual_review_required_without_critical_failure():
    from src.assistant.llm_benchmark import weighted_score

    fixture = fixture_with_registry()
    fixture["expected_status"] = "explanation"
    fixture["question"] = "Explain the plan."
    response = json.dumps({
        "status": "explanation",
        "summary": "The plan is explained.",
        "claims": [{
            "text": "The plan is explained.",
            "evidence_ids": ["ev-assignments"],
            "facts": [{"type": "causal", "cause": "weather"}],
        }],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert not result.critical_failures
    assert result.manual_review_required is True
    score = weighted_score(result)
    assert score["provisional"] is True
    assert score["provisional"] is result.manual_review_required
