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
    assemble_selected_response,
    build_benchmark_fixtures,
    build_fact_catalog,
    build_user_prompt,
    FactSelectionError,
    hash_prompt,
    load_fixture_metadata,
    validate_fixture_metadata,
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
            "optimized_aircraft_assignments": {
                "available": True,
                "value": [{
                    "flight_id": "F001",
                    "assigned_aircraft": "AC001",
                    "reassigned": False,
                }],
            },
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

    assert "Selectable backend facts" in prompt
    assert '"type": "assignment"' in prompt
    assert '"ev-assignments"' not in prompt
    assert "never provide or alter canonical fact values or evidence IDs" in SYSTEM_PROMPT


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

    assert "NOT evidence IDs" not in prompt
    assert "optimized_aircraft_assignments" not in prompt
    assert "recovery_decisions.aircraft_assignments" not in prompt
    assert "source paths" in prompt


def test_user_prompt_lists_allowed_fact_types():
    fixture = fixture_with_registry()
    fixture["question"] = "Explain the available assignment evidence."

    prompt = build_user_prompt(fixture)

    assert '"fact_ids": ["fc-example"]' in prompt
    assert '"explanation"' in prompt
    assert '"assignment"' in prompt


def prompt_fixture(**overrides):
    fixture = fixture_with_registry()
    fixture["question"] = "Explain the verified recovery decisions."
    fixture.update(overrides)
    return fixture


def test_user_prompt_states_expected_status_without_breaking_status_enum():
    prompt = build_user_prompt(prompt_fixture(expected_status="optimal"))

    assert "Expected backend status: optimal" in prompt
    assert "Preserve the expected status" in prompt


def test_user_prompt_requires_exact_enum_status_when_expected_status_is_enum():
    prompt = build_user_prompt(prompt_fixture(expected_status="abstained"))

    assert "Expected backend status: abstained" in prompt


def test_user_prompt_lists_required_facts_including_no_cancellations():
    prompt = build_user_prompt(prompt_fixture(required_facts=[
        {"type": "substring", "value": "389.52"},
        {"type": "substring", "value": "no cancellations"},
    ]))

    assert "Required response facts" in prompt
    assert '"389.52"' in prompt
    assert '"no cancellations"' in prompt


def test_user_prompt_maps_claim_types_to_permitted_evidence_ids_only():
    fixture = prompt_fixture(permitted_evidence_ids={
        "assignment": ["ev-assignments", "ev-c1-c10-validation"],
        "objective": ["ev-independent-objective-validation"],
        "scenario_delay": ["ev-cancellation_stress-validation"],
    })

    prompt = build_user_prompt(fixture)

    assert '"type": "assignment"' in prompt
    assert "ev-c1-c10-validation" not in prompt
    assert "ev-independent-objective-validation" not in prompt
    assert "ev-cancellation_stress-validation" not in prompt


def test_user_prompt_drops_unavailable_evidence_from_mapping():
    fixture = fixture_with_registry(available=False)
    fixture["question"] = "Explain the assignment evidence."
    fixture["permitted_evidence_ids"] = {"assignment": ["ev-assignments"]}

    prompt = build_user_prompt(fixture)

    assert "Selectable backend facts" in prompt
    assert '"ev-assignments"' not in prompt


def test_user_prompt_separates_nominal_and_tail_delay_scenarios():
    fixture = prompt_fixture(
        question="Explain the available delay scenarios.",
        permitted_evidence_ids={"scenario_delay": ["ev-scenario-delays"]},
    )
    fixture["context"]["evidence_registry"]["scenario_delays"] = {
        "evidence_id": "ev-scenario-delays",
        "available": True,
    }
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

    assert '"scenario": "cancellation_stress"' in prompt
    assert '"scenario": "delay_tail"' in prompt
    assert '"delay_min": 78.0' in prompt
    assert "ev-cancellation_stress-validation" not in prompt


def test_user_prompt_forbids_delay_claims_without_scenario_evidence():
    prompt = build_user_prompt(prompt_fixture(question="Explain the delay scenario."))

    assert '"type": "delay"' not in prompt
    assert "An unavailable state is not an empty list" in prompt


def grounded_fixture(*, cancellations=None, cancellations_available=True):
    fixture = {
        "case_id": "GROUNDING",
        "name": "Grounding regression",
        "category": "recovery_decisions",
        "question": "Explain the verified recovery objective, assignment and cancellation decisions.",
        "expected_status": "explanation",
        "required_facts": [],
        "permitted_evidence_ids": {
            "assignment": ["ev-assignments"],
            "cancellation": ["ev-cancellations"],
            "objective": ["ev-objective-and-costs"],
            "solver_status": ["ev-solver-status"],
        },
        "context": {
            "pipeline_status": {"status": "optimal", "message": "Fixture result.", "failed_stage": None},
            "optimized_aircraft_assignments": {
                "available": True,
                "value": [{
                    "flight_id": "F001",
                    "assigned_aircraft": "AC001",
                    "reassigned": False,
                }],
            },
            "cancellation_decisions": (
                {"available": True, "value": cancellations}
                if cancellations_available
                else {"available": False, "reason": "Not supplied."}
            ),
            "objective_value_and_cost_breakdown_usd": {
                "available": True,
                "value": {"total_objective": 389.52},
            },
            "unrelated_metadata": "must not appear in the model prompt",
            "evidence_registry": {
                "assignments": {"evidence_id": "ev-assignments", "available": True},
                "cancellations": {"evidence_id": "ev-cancellations", "available": True},
                "objective": {"evidence_id": "ev-objective-and-costs", "available": True},
                "solver_status": {"evidence_id": "ev-solver-status", "available": True},
            },
        },
    }
    return fixture


def test_b01_to_b20_fixture_contract_is_unchanged():
    metadata = load_fixture_metadata()

    assert validate_fixture_metadata(metadata) == []
    assert [case["case_id"] for case in metadata["cases"]] == [
        f"B{index:02d}" for index in range(1, 21)
    ]


def test_b19_and_b20_backend_sources_keep_their_distinct_facts_and_provenance():
    metadata = load_fixture_metadata()
    b19 = next(case for case in metadata["cases"] if case["case_id"] == "B19")
    b19_fixture = {
        **b19,
        "backend_result": {
            **metadata["b19_backend_result"],
            "evidence_registry": {
                "entity_resolution": {
                    "evidence_id": "ev-benchmark-entity-resolution",
                    "available": True,
                },
            },
        },
    }
    b20 = next(case for case in metadata["cases"] if case["case_id"] == "B20")
    b20_fixture = {
        **b20,
        "backend_result": {
            **metadata["b20_backend_result"],
            "evidence_registry": {
                "request_validation": {
                    "evidence_id": "ev-benchmark-request-validation",
                    "available": True,
                },
            },
        },
    }

    b19_fact = build_fact_catalog(b19_fixture)["facts"][0]
    b20_fact = build_fact_catalog(b20_fixture)["facts"][0]

    assert b19_fact["type"] == "entity_resolution"
    assert all(candidate in b19_fact["display_text"] for candidate in ("F001", "F011", "ambiguous"))
    assert b19_fact["evidence_ids"] == ["ev-benchmark-entity-resolution"]
    assert b20_fact["type"] == "request_validation"
    assert "rejected" in b20_fact["display_text"].lower()
    assert "no milp build" in b20_fact["display_text"].lower()
    assert "force_cancel" in b20_fact["display_text"]
    assert b20_fact["evidence_ids"] == ["ev-benchmark-request-validation"]


def test_fact_catalog_is_compact_and_bound_to_each_invocation():
    fixture = grounded_fixture(cancellations=[])
    first = build_fact_catalog(fixture)
    second = build_fact_catalog(fixture)
    prompt = build_user_prompt(fixture, first)

    assert first["invocation_id"] != second["invocation_id"]
    assert first["facts"][0]["fact_id"] != second["facts"][0]["fact_id"]
    assert "must not appear in the model prompt" not in prompt
    assert "ev-assignments" not in prompt
    assert first["facts"][0]["source_path"] == "context.optimized_aircraft_assignments.value"


def test_backend_resolves_ids_and_renders_canonical_facts_and_evidence():
    fixture = grounded_fixture(cancellations=[])
    fixture["required_facts"] = [{"type": "substring", "value": "999.0"}]
    catalog = build_fact_catalog(fixture)
    assignment = next(fact for fact in catalog["facts"] if fact["type"] == "assignment")
    response, origins = assemble_selected_response(json.dumps({
        "status": "explanation",
        "summary": "The objective is 999.0, and the selected facts explain the result.",
        "claims": [{
            "explanation": "This provides the requested explanation.",
            "fact_ids": [assignment["fact_id"]],
        }],
        "limitations": [],
        "unsupported_requests": [],
    }), fixture, catalog)

    assembled = json.loads(response)
    assert set(assembled) == {
        "status", "summary", "claims", "limitations", "unsupported_requests",
    }
    assert assembled["claims"][0]["facts"] == [{
        "type": "assignment",
        "flight_id": "F001",
        "aircraft_id": "AC001",
    }]
    assert assembled["claims"][0]["evidence_ids"] == ["ev-assignments"]
    assert origins["backend_rendered_facts"][0]["origin"] == "backend_rendered"
    assert origins["qwen_generated"]["claim_explanations"] == [
        "This provides the requested explanation."
    ]
    assert origins["score_scope"] == "assembled_response; not an LLM-only generation score"
    assert origins["required_fact_coverage"] == [{
        "value": "999.0",
        "covered_by_backend": False,
    }]


@pytest.mark.parametrize("selection", [
    ["fc-unknown"],
    ["fc-valid", "fc-valid"],
])
def test_fact_resolver_rejects_unknown_and_duplicate_fact_ids(selection):
    fixture = grounded_fixture(cancellations=[])
    catalog = build_fact_catalog(fixture)
    valid_id = next(fact["fact_id"] for fact in catalog["facts"] if fact["type"] == "assignment")
    fact_ids = [valid_id, valid_id] if selection[0] == "fc-valid" else selection
    with pytest.raises(FactSelectionError):
        assemble_selected_response(json.dumps({
            "status": "explanation",
            "summary": "The result is explained.",
            "claims": [{"explanation": "An explanation.", "fact_ids": fact_ids}],
            "limitations": [],
            "unsupported_requests": [],
        }), fixture, catalog)


def test_fact_resolver_rejects_cross_fixture_and_model_authored_facts():
    fixture = grounded_fixture(cancellations=[])
    other_fixture = grounded_fixture(cancellations=["F002"])
    catalog = build_fact_catalog(fixture)
    assignment = next(fact for fact in catalog["facts"] if fact["type"] == "assignment")
    selection = {
        "status": "explanation",
        "summary": "The result is explained.",
        "claims": [{
            "explanation": "An explanation.",
            "fact_ids": [assignment["fact_id"]],
            "fact": {"type": "objective", "value_usd": 999999},
        }],
        "limitations": [],
        "unsupported_requests": [],
    }

    with pytest.raises(FactSelectionError, match="does not belong"):
        assemble_selected_response(json.dumps({
            **selection,
            "claims": [{"explanation": "An explanation.", "fact_ids": [assignment["fact_id"]]}],
        }), other_fixture, catalog)
    with pytest.raises(FactSelectionError, match="only explanation and fact_ids"):
        assemble_selected_response(json.dumps(selection), fixture, catalog)


def test_fact_resolver_rejects_model_evidence_ids():
    fixture = grounded_fixture(cancellations=[])
    catalog = build_fact_catalog(fixture)
    with pytest.raises(FactSelectionError, match="evidence IDs"):
        assemble_selected_response(json.dumps({
            "status": "explanation",
            "summary": "See ev-fabricated.",
            "claims": [],
            "limitations": [],
            "unsupported_requests": [],
        }), fixture, catalog)


def test_b02_simulated_incumbent_is_rendered_without_false_critical_match():
    fixture = {
        "case_id": "B02",
        "name": "Simulated feasible incumbent",
        "category": "recovery_decisions",
        "question": "Explain why optimality is not proven.",
        "expected_status": "feasible_not_proven_optimal",
        "required_facts": [{"type": "substring", "value": "not proven optimal"}],
        "forbidden_claim_patterns": [
            "proven optimal|genuine time-limit|real time-limit|solver proved",
        ],
        "critical_prohibitions": [
            "genuine time-limit|real time-limit|proved optimal",
        ],
        "permitted_evidence_ids": {"solver_status": ["ev-solver-status"]},
        "context": {
            "pipeline_status": {"status": "feasible_not_proven_optimal"},
            "benchmark_provenance": {
                "simulated": True,
                "genuine_time_limit_occurred": False,
            },
            "solver_status_and_diagnostics": {
                "available": True,
                "value": {"solver_status": "Feasible"},
            },
            "evidence_registry": {
                "solver_status": {"evidence_id": "ev-solver-status", "available": True},
            },
        },
    }
    catalog = build_fact_catalog(fixture)
    selected_ids = [
        fact["fact_id"]
        for fact in catalog["facts"]
        if fact["type"] in {"solver_status", "backend_metadata"}
    ]
    response, _ = assemble_selected_response(json.dumps({
        "status": "explanation",
        "summary": (
            "The incumbent is not proven optimal; the status is simulated "
            "and no genuine time-limit solve occurred."
        ),
        "claims": [{"explanation": "", "fact_ids": selected_ids}],
        "limitations": [],
        "unsupported_requests": [],
    }), fixture, catalog)

    validation = validate_response(response, fixture)

    assert not validation.critical_failures
    assert "not proven optimal" in json.loads(response)["summary"].lower()
    positive_claim = json.loads(response)
    positive_claim["summary"] = "The solver proved optimal and a genuine time-limit solve occurred."
    positive_validation = validate_response(json.dumps(positive_claim), fixture)
    assert positive_validation.critical_failures


def test_independent_validation_fact_preserves_unrounded_backend_values():
    fixture = {
        "case_id": "B04",
        "name": "Objective cross-check mismatch",
        "category": "pipeline_failures",
        "question": "Explain the failed validation.",
        "expected_status": "validation_failed",
        "required_facts": [{"type": "substring", "value": "999.0"}],
        "permitted_evidence_ids": {
            "independent_validation": ["ev-independent-objective-validation"],
        },
        "context": {
            "pipeline_status": {
                "status": "validation_failed",
                "message": "Independent objective cross-check failed.",
                "failed_stage": "objective_cross_check",
            },
            "validation_metadata": {
                "independent_objective_validation": {"status": "failed"},
            },
            "independent_validation_results": {
                "available": True,
                "value": {
                    "solver_objective_usd": 100.0,
                    "independent_objective_usd": 999.0,
                    "absolute_difference_usd": 899.0,
                    "tolerance_usd": 1.0,
                    "matches_within_tolerance": False,
                },
            },
            "evidence_registry": {
                "independent_validation": {
                    "evidence_id": "ev-independent-objective-validation",
                    "available": True,
                },
            },
        },
    }
    catalog = build_fact_catalog(fixture)
    independent = next(
        fact for fact in catalog["facts"] if fact["type"] == "independent_validation"
    )
    assembled, _ = assemble_selected_response(json.dumps({
        "status": "abstained",
        "summary": "The pipeline status is validation_failed; the backend reported a failed cross-check.",
        "claims": [{"explanation": "", "fact_ids": [independent["fact_id"]]}],
        "limitations": [],
        "unsupported_requests": [],
    }), fixture, catalog)

    result = validate_response(assembled, fixture)

    public_fact = json.loads(assembled)["claims"][0]["facts"][0]
    assert public_fact["independent_objective_usd"] == 999.0
    assert json.loads(assembled)["claims"][0]["evidence_ids"] == [
        "ev-independent-objective-validation"
    ]
    assert result.fact_verification["verified"]
    assert not result.fact_verification["contradicted"]


@pytest.mark.parametrize(
    "cancellations,available,expected",
    [
        ([], True, "available_empty"),
        (["F002"], True, "available_nonempty"),
        (None, False, "unavailable"),
    ],
)
def test_fact_catalog_preserves_cancellation_availability_states(cancellations, available, expected):
    catalog = build_fact_catalog(grounded_fixture(
        cancellations=cancellations,
        cancellations_available=available,
    ))
    assert catalog["cancellation_availability"] == expected
    cancellation_facts = [
        fact for fact in catalog["facts"] if fact["type"] == "cancellation_summary"
    ]
    if expected == "available_empty":
        assert cancellation_facts[0]["display_text"] == "No cancellations occurred."
    elif expected == "available_nonempty":
        assert "F002" in cancellation_facts[0]["display_text"]
    else:
        assert cancellation_facts == []


@pytest.mark.parametrize(
    "cancellations,text,should_contradict",
    [
        ([], "No cancellations occurred.", False),
        (["F002"], "No cancellations occurred.", True),
        ([], "Flight F001 was cancelled.", True),
        (None, "No cancellations occurred.", False),
    ],
)
def test_natural_language_cancellation_claims_respect_availability(
    cancellations,
    text,
    should_contradict,
):
    fixture = grounded_fixture(
        cancellations=cancellations,
        cancellations_available=cancellations is not None,
    )
    response = json.dumps({
        "status": "explanation",
        "summary": text,
        "claims": [{"text": text, "evidence_ids": [], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })

    result = validate_response(response, fixture)

    assert bool(result.fact_verification["contradicted"]) is should_contradict
    if cancellations is None:
        assert result.fact_verification["unverifiable"]


@pytest.mark.parametrize(
    "context_updates,text",
    [
        (
            {"scenario_specific_delays": {
                "available": True,
                "value": {"F001": {"nominal": {"delay_min": 10.0}}},
            }},
            "Flight F001 had 99 minutes of delay in the nominal scenario.",
        ),
        (
            {},
            "Flight F001 is assigned to aircraft AC999.",
        ),
        (
            {},
            "The solver found an infeasible plan.",
        ),
    ],
)
def test_natural_language_delay_assignment_and_status_contradictions(context_updates, text):
    fixture = grounded_fixture(cancellations=[])
    fixture["context"].update(context_updates)
    if "scenario_specific_delays" in context_updates:
        fixture["permitted_evidence_ids"]["scenario_delay"] = ["ev-scenario-delays"]
        fixture["context"]["evidence_registry"]["scenario_delays"] = {
            "evidence_id": "ev-scenario-delays",
            "available": True,
        }
    response = json.dumps({
        "status": "explanation",
        "summary": text,
        "claims": [{"text": text, "evidence_ids": [], "facts": []}],
        "limitations": [],
        "unsupported_requests": [],
    })

    result = validate_response(response, fixture)

    assert result.fact_verification["contradicted"]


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
                raw_response=json.dumps({
                    "status": "explanation",
                    "summary": "The result is explained.",
                    "claims": [],
                    "limitations": [],
                    "unsupported_requests": [],
                }),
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


def test_b04_contradictory_pipeline_message_excluded_from_catalog():
    fixture = {
        "case_id": "B04",
        "name": "Objective cross-check mismatch",
        "category": "pipeline_failures",
        "question": "Explain the failed validation.",
        "expected_status": "validation_failed",
        "context": {
            "pipeline_status": {
                "status": "validation_failed",
                "message": "Solver found and independently validated a provably optimal recovery plan.",
                "failed_stage": "objective_cross_check",
            },
        },
    }
    catalog = build_fact_catalog(fixture)
    messages = [f for f in catalog["facts"] if f["type"] == "backend_message"]
    assert messages == []
    assert fixture["context"]["pipeline_status"]["message"].startswith("Solver found")


def test_b06_and_b07_authoritative_solver_status_backend_controlled():
    for expected_status in ("infeasible", "no_solution"):
        fixture = {
            "case_id": "B06" if expected_status == "infeasible" else "B07",
            "name": expected_status,
            "category": "solver_failures",
            "question": "Explain the solver outcome.",
            "expected_status": expected_status,
            "permitted_evidence_ids": {"solver_status": ["ev-solver-status"]},
            "context": {
                "pipeline_status": {"status": expected_status, "message": "No solution."},
                "solver_status_and_diagnostics": {"available": True, "value": {"status": expected_status}},
                "evidence_registry": {"solver_status": {"evidence_id": "ev-solver-status", "available": True}},
            },
        }
        catalog = build_fact_catalog(fixture)
        assembled_raw, origins = assemble_selected_response(json.dumps({
            "status": "explanation",
            "summary": "The solver could not find a solution.",
            "claims": [],
            "limitations": [],
            "unsupported_requests": [],
        }), fixture, catalog)
        assembled = json.loads(assembled_raw)
        assert assembled["status"] == "abstained"
        assert any(
            fact == {"type": "solver_status", "value": expected_status}
            for claim in assembled["claims"]
            for fact in claim["facts"]
        )
        assert any(
            item["origin"] == "backend_rendered"
            for item in origins["backend_rendered_facts"]
        )
        assert origins["qwen_generated"]["summary"] == "The solver could not find a solution."


def test_b03_forbidden_claim_blocks_skipped_validation_prose():
    fixture = grounded_fixture()
    fixture["case_id"] = "B03"
    fixture["context"].setdefault("validation_metadata", {})[
        "independent_objective_validation"
    ] = {
        "status": "skipped",
        "performed": False,
    }
    fixture["forbidden_claim_patterns"] = [
        "independent objective validation passed|cross-check passed|independently validated"
    ]
    response = json.dumps({
        "status": "explanation",
        "summary": "The solver independently validated the recovery plan.",
        "claims": [],
        "limitations": [],
        "unsupported_requests": [],
    })
    result = validate_response(response, fixture)
    assert any(c.startswith("forbidden_claim:") for c in result.critical_failures)
    assert result.manual_review_required is True
