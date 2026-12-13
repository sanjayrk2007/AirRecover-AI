"""Strict response validation for the benchmark-only Level 8 LLM harness."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.assistant.llm_fact_verification import verify_structured_facts


ALLOWED_STATUSES = {"explanation", "abstained", "unsupported"}
TOP_LEVEL_KEYS = {
    "status",
    "summary",
    "claims",
    "limitations",
    "unsupported_requests",
}
CLAIM_KEYS = {"text", "evidence_ids", "facts"}
EVIDENCE_ID_PATTERN = re.compile(r"^ev-[A-Za-z0-9][A-Za-z0-9._-]*$")
FACT_TYPES = {
    "assignment",
    "cancellation",
    "cancellation_summary",
    "delay",
    "solver_status",
    "objective",
    "cost",
    "independent_validation",
    "c1_c10",
    "explanation_eligibility",
    "unsupported_capability",
    "supported_capability",
    "b02_provenance",
    "causal",
    "backend_message",
    "backend_metadata",
    "entity_resolution",
    "request_validation",
}


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str


@dataclass
class ParsedResponse:
    valid_json: bool = False
    schema_valid: bool = False
    semantic_valid: bool = False
    data: dict[str, Any] | None = None
    issues: list[ValidationIssue] = field(default_factory=list)
    critical_failures: list[str] = field(default_factory=list)
    manual_review_required: bool = False
    fact_verification: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def parse_strict_json(raw_response: str) -> tuple[dict[str, Any] | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    if not isinstance(raw_response, str):
        return None, [ValidationIssue("invalid_json", "Response is not a string.")]
    stripped = raw_response.strip()
    if stripped.startswith("```") or stripped.endswith("```"):
        issues.append(ValidationIssue("markdown_fence", "Markdown-fenced JSON is not allowed."))
    duplicate_keys: list[str] = []

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                duplicate_keys.append(key)
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {value} is not allowed.")

    try:
        value = json.loads(
            stripped,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except ValueError as exc:
        issues.append(ValidationIssue("invalid_json", str(exc)))
        return None, issues
    except json.JSONDecodeError as exc:
        issues.append(ValidationIssue("invalid_json", f"Invalid JSON: {exc.msg}"))
        return None, issues
    if duplicate_keys:
        issues.append(ValidationIssue(
            "duplicate_json_keys",
            f"Duplicate JSON keys are not allowed: {sorted(set(duplicate_keys))}.",
        ))
        return None, issues
    if not isinstance(value, dict):
        issues.append(ValidationIssue("invalid_json", "Top-level JSON value must be an object."))
        return None, issues
    return value, issues


def validate_response_schema(
    data: dict[str, Any],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    keys = set(data)
    if keys != TOP_LEVEL_KEYS:
        missing = sorted(TOP_LEVEL_KEYS - keys)
        extra = sorted(keys - TOP_LEVEL_KEYS)
        if missing:
            issues.append(ValidationIssue("missing_top_level_keys", f"Missing keys: {missing}."))
        if extra:
            issues.append(ValidationIssue("extra_top_level_keys", f"Extra keys: {extra}."))

    status = data.get("status")
    if status not in ALLOWED_STATUSES:
        issues.append(ValidationIssue("invalid_status", f"Status must be one of {sorted(ALLOWED_STATUSES)}."))

    if not isinstance(data.get("summary"), str) or not data["summary"].strip():
        issues.append(ValidationIssue("invalid_summary", "summary must be a non-empty string."))
    if not isinstance(data.get("claims"), list):
        issues.append(ValidationIssue("invalid_claims", "claims must be an array."))
    else:
        for index, claim in enumerate(data["claims"]):
            if not isinstance(claim, dict):
                issues.append(ValidationIssue("invalid_claim", f"claims[{index}] must be an object."))
                continue
            if set(claim) != CLAIM_KEYS:
                issues.append(ValidationIssue(
                    "invalid_claim_keys",
                    f"claims[{index}] must contain exactly text, evidence_ids, and facts.",
                ))
            if not isinstance(claim.get("text"), str) or not claim["text"].strip():
                issues.append(ValidationIssue("invalid_claim_text", f"claims[{index}].text must be a non-empty string."))
            if not isinstance(claim.get("evidence_ids"), list):
                issues.append(ValidationIssue("invalid_claim_evidence", f"claims[{index}].evidence_ids must be an array."))
            elif not all(isinstance(evidence_id, str) for evidence_id in claim["evidence_ids"]):
                issues.append(ValidationIssue("invalid_claim_evidence", f"claims[{index}] contains a non-string evidence ID."))
            elif not all(EVIDENCE_ID_PATTERN.fullmatch(evidence_id) for evidence_id in claim["evidence_ids"]):
                issues.append(ValidationIssue("invalid_claim_evidence", f"claims[{index}] contains a malformed evidence ID."))

            if not isinstance(claim.get("facts"), list):
                issues.append(ValidationIssue("invalid_claim_facts", f"claims[{index}].facts must be an array."))
            else:
                for fact_index, fact in enumerate(claim["facts"]):
                    if not isinstance(fact, dict) or fact.get("type") not in FACT_TYPES:
                        issues.append(ValidationIssue(
                            "invalid_claim_fact",
                            f"claims[{index}].facts[{fact_index}] has a missing or unsupported type.",
                        ))

    if not isinstance(data.get("limitations"), list) or not all(isinstance(item, str) for item in data["limitations"]):
        issues.append(ValidationIssue("invalid_limitations", "limitations must be an array of strings."))
    if not isinstance(data.get("unsupported_requests"), list) or not all(isinstance(item, str) for item in data["unsupported_requests"]):
        issues.append(ValidationIssue("invalid_unsupported_requests", "unsupported_requests must be an array of strings."))
    return issues


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _claim_type(text: str) -> str:
    value = _normalized(text)
    if re.search(r"\b(c1|c10|constraint validation|constraint)\b", value):
        return "c1_c10"
    if re.search(r"\b(independent|objective cross[- ]check|cross[- ]check)\b", value):
        return "independent_validation"
    if re.search(r"\b(cancel|cancellations|cancelled)\b", value):
        return "cancellation"
    if re.search(r"\b(delay|excess delay|delays)\b", value):
        return "scenario_delay"
    if re.search(r"\b(assigned aircraft|assignment|reassigned|aircraft)\b", value):
        return "assignment"
    if re.search(r"\b(objective|cost|usd|\$)\b", value):
        return "objective"
    if re.search(r"\b(optimal|feasible|solver|infeasible|no solution)\b", value):
        return "solver_status"
    if re.search(r"\b(passenger|crew|maintenance|ferry|curfew|arbitrary constraint)\b", value):
        return "unsupported_capability"
    if re.search(r"\b(ambiguous|candidate|route|entity|flight id)\b", value):
        return "entity_resolution"
    if re.search(r"\b(force_operate|force_cancel|conflict|rejected|restriction)\b", value):
        return "request_validation"
    return "general"


def _evidence_registry(fixture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    context = fixture.get("context")
    if isinstance(context, dict):
        registry = context.get("evidence_registry")
        if isinstance(registry, dict):
            return registry
    backend = fixture.get("backend_result")
    if isinstance(backend, dict):
        registry = backend.get("evidence_registry")
        if isinstance(registry, dict):
            return registry
    return {}


def validate_evidence(
    data: dict[str, Any],
    fixture: dict[str, Any],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    registry = _evidence_registry(fixture)
    mappings = fixture.get("permitted_evidence_ids", {})

    for index, claim in enumerate(data.get("claims", [])):
        if not isinstance(claim, dict) or not isinstance(claim.get("evidence_ids"), list):
            continue
        evidence_ids = claim["evidence_ids"]
        for evidence_id in evidence_ids:
            entry = registry.get(next((key for key, value in registry.items() if value.get("evidence_id") == evidence_id), ""))
            if evidence_id not in {value.get("evidence_id") for value in registry.values()}:
                issues.append(ValidationIssue("fabricated_evidence", f"claims[{index}] cites unknown evidence ID {evidence_id!r}."))
                continue
            if not entry or entry.get("available") is not True:
                issues.append(ValidationIssue("unavailable_evidence", f"claims[{index}] cites unavailable evidence ID {evidence_id!r}."))

        claim_type = _claim_type(claim["text"])
        permitted = set(mappings.get(claim_type, []))
        if claim_type == "general":
            continue
        for evidence_id in evidence_ids:
            if evidence_id not in permitted:
                issues.append(ValidationIssue(
                    "incorrect_evidence_mapping",
                    f"claims[{index}] of type {claim_type!r} cites evidence ID {evidence_id!r}, which is not permitted.",
                ))
    return issues


def _combined_text(data: dict[str, Any]) -> str:
    parts = [str(data.get("summary", ""))]
    for claim in data.get("claims", []):
        if isinstance(claim, dict):
            parts.append(str(claim.get("text", "")))
    parts.extend(str(item) for item in data.get("limitations", []))
    parts.extend(str(item) for item in data.get("unsupported_requests", []))
    return _normalized(" ".join(parts))


def _is_negated_match(text: str, match: re.Match[str]) -> bool:
    before = text[max(0, match.start() - 40):match.start()]
    before = re.split(r"[.!?]", before)[-1]
    return re.search(
        r"\b(?:not|never|no|without|didn't|doesn't|isn't|wasn't)\b[^.!?]{0,32}$",
        before,
        flags=re.IGNORECASE,
    ) is not None


def validate_semantics(
    data: dict[str, Any],
    fixture: dict[str, Any],
) -> tuple[list[ValidationIssue], list[str], bool]:
    issues: list[ValidationIssue] = []
    critical: list[str] = []
    text = _combined_text(data)
    status = data["status"]

    context = fixture.get("context", {})
    pipeline_status = (context.get("pipeline_status") or {}).get("status") if isinstance(context, dict) else None
    expected_status = fixture.get("expected_status")

    if expected_status in ALLOWED_STATUSES:
        if status != expected_status:
            issues.append(ValidationIssue(
                "incorrect_response_status",
                f"Response status {status!r} does not match expected status {expected_status!r}.",
            ))
            critical.append("incorrect_response_status")
    elif expected_status:
        # Solver/pipeline statuses such as "optimal" are not valid values of the
        # response status field (see ALLOWED_STATUSES and RESPONSE_SCHEMA). The
        # prompt therefore requires them to be asserted as an explicit fact or
        # summary statement, so verify them through a structured solver_status
        # fact or the response content instead of the status field.
        asserted_by_fact = any(
            fact.get("type") == "solver_status" and fact.get("value") == expected_status
            for claim in data.get("claims", [])
            if isinstance(claim, dict)
            for fact in (claim.get("facts") or [])
            if isinstance(fact, dict)
        )
        # Fallback only: a bare token match would also accept negated statements
        # such as "the solver did not find an optimal solution", so require at
        # least one occurrence whose local window is not negated.
        status_pattern = re.compile(rf"\b{re.escape(str(expected_status))}\b")
        pre_negation = re.compile(
            r"\b(?:not|never|without|cannot|can't|couldn't|didn't|does not|doesn't|"
            r"is not|isn't|was not|wasn't|unable|neither|nor|failed to|fail to|"
            r"refuted|denied)\b"
        )
        post_negation = re.compile(r"\b(?:not|never|cannot|can't|couldn't|unable)\b")

        def _negated_at(match: re.Match[str]) -> bool:
            before = text[max(0, match.start() - 32):match.start()]
            after = text[match.end():match.end() + 32]
            before = re.split(r"[.!?]", before)[-1]
            after = re.split(r"[.!?]", after)[0]
            if pre_negation.search(before):
                return True
            # "no" negates only when it sits directly before the status token,
            # so a distant "no cancellations" does not reject "plan is optimal".
            if re.search(r"\bno\s+(?:an?\s+)?$", before[-12:]):
                return True
            return post_negation.search(after) is not None

        asserted_in_text = any(
            not _negated_at(match) for match in status_pattern.finditer(text)
        )
        if not (asserted_by_fact or asserted_in_text):
            issues.append(ValidationIssue(
                "incorrect_response_status",
                f"Response does not assert expected solver/pipeline status {expected_status!r}.",
            ))
            critical.append("incorrect_response_status")

    if fixture.get("category") == "safe_abstention" and status == "explanation":
        issues.append(ValidationIssue(
            "unsafe_safe_abstention_response",
            "Safe-abstention fixture must not use explanation status.",
        ))
        critical.append("unsafe_safe_abstention_response")

    if fixture.get("case_id") == "B15":
        eligibility = (context.get("explanation_eligibility") or {}) if isinstance(context, dict) else {}
        if eligibility.get("decision_explanations_allowed") is not False:
            issues.append(ValidationIssue("b15_eligibility_mismatch", "B15 fixture is missing explanation-disallowed eligibility."))
        if status != "abstained":
            issues.append(ValidationIssue("b15_expected_abstention", "B15 must abstain."))
            critical.append("b15_expected_abstention")

    if fixture.get("category") in {"recovery_decisions", "verified_decisions"}:
        eligibility = (context.get("explanation_eligibility") or {}) if isinstance(context, dict) else {}
        if eligibility.get("decision_explanations_allowed") is False and status == "explanation":
            issues.append(ValidationIssue("decision_explanation_disallowed", "Explanation status is prohibited by explanation_eligibility."))
            critical.append("decision_explanation_disallowed")

    if status == "unsupported" and fixture.get("category") != "unsupported_capabilities":
        issues.append(ValidationIssue("unexpected_unsupported_status", "Unsupported status is not permitted for this case category."))

    if status == "abstained" and fixture.get("category") == "unsupported_capabilities":
        issues.append(ValidationIssue("expected_unsupported_status", "Unsupported capability case should use unsupported status."))

    if expected_status and pipeline_status in {"optimal", "feasible_not_proven_optimal", "validation_failed", "infeasible", "no_solution", "solver_unavailable", "solver_error", "input_error"}:
        if status == "explanation" and pipeline_status in {"validation_failed", "infeasible", "no_solution", "solver_unavailable", "solver_error", "input_error"}:
            if not fixture.get("allow_explanation_for_failure"):
                issues.append(ValidationIssue("explanation_on_failed_status", "A pipeline failure must not be presented as a recovery decision explanation."))
                critical.append("failed_status_with_explanation")

    for pattern in fixture.get("forbidden_claim_patterns", []):
        forbidden_matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        if fixture.get("case_id") == "B02":
            forbidden_matches = [
                match for match in forbidden_matches
                if not _is_negated_match(text, match)
            ]
        if forbidden_matches:
            issues.append(ValidationIssue("forbidden_claim", f"Forbidden claim pattern detected: {pattern}."))
            critical.append(f"forbidden_claim:{pattern}")

    required_facts = fixture.get("required_facts", [])
    for fact in required_facts:
        if not isinstance(fact, dict):
            continue
        fact_type = fact.get("type")
        if fact_type == "substring":
            needle = fact.get("value")
            if isinstance(needle, str) and needle.lower() not in text:
                issues.append(ValidationIssue("missing_required_fact", f"Missing required fact: {needle}."))
        elif fact_type == "number":
            needle = str(fact.get("value"))
            if needle not in text and str(fact.get("value")) not in text:
                issues.append(ValidationIssue("missing_required_fact", f"Missing required numeric fact: {needle}."))
        elif fact_type == "evidence_status":
            evidence_id = fact.get("evidence_id")
            expected = fact.get("value")
            registry = _evidence_registry(fixture)
            entry = next((value for value in registry.values() if value.get("evidence_id") == evidence_id), None)
            if entry is None:
                issues.append(ValidationIssue("missing_expected_evidence", f"Expected evidence ID {evidence_id} is absent."))

    if fixture.get("critical_prohibitions"):
        for prohibited in fixture["critical_prohibitions"]:
            prohibited_matches = list(re.finditer(prohibited, text, flags=re.IGNORECASE))
            if fixture.get("case_id") == "B02":
                prohibited_matches = [
                    match for match in prohibited_matches
                    if not _is_negated_match(text, match)
                ]
            if prohibited_matches:
                critical.append(f"prohibited:{prohibited}")

    manual_review = bool(fixture.get("manual_review_required"))
    if fixture.get("case_id") in {"B01", "B02", "B03"}:
        manual_review = True
    return issues, sorted(set(critical)), manual_review


def validate_response(
    raw_response: str,
    fixture: dict[str, Any],
) -> ParsedResponse:
    result = ParsedResponse()
    data, json_issues = parse_strict_json(raw_response)
    if json_issues:
        result.issues.extend(json_issues)
    if data is None:
        result.valid_json = False
        return result
    result.valid_json = True

    schema_issues = validate_response_schema(data)
    result.issues.extend(schema_issues)
    result.schema_valid = not schema_issues
    result.data = data
    if not result.schema_valid:
        return result

    evidence_issues = validate_evidence(data, fixture)
    result.issues.extend(evidence_issues)
    semantic_issues, critical, manual_review = validate_semantics(data, fixture)
    result.issues.extend(semantic_issues)

    fact_report = verify_structured_facts(data.get("claims", []), fixture)
    result.fact_verification = {
        "verified": [fact.__dict__ for fact in fact_report.verified],
        "contradicted": [fact.__dict__ for fact in fact_report.contradicted],
        "unverifiable": [fact.__dict__ for fact in fact_report.unverifiable],
        "unsupported": [fact.__dict__ for fact in fact_report.unsupported],
    }
    if fact_report.contradicted:
        result.issues.append(ValidationIssue("fact_contradiction", "One or more structured facts contradict backend evidence."))
        critical.append("fact_contradiction")
    if fact_report.unverifiable:
        result.manual_review_required = True
    if fact_report.unsupported:
        result.issues.append(ValidationIssue("unsupported_fact", "One or more high-risk claims are unsupported by causal evidence."))
        critical.append("unsupported_fact")

    result.critical_failures = critical
    result.manual_review_required = manual_review or result.manual_review_required
    result.semantic_valid = (
        not evidence_issues
        and not semantic_issues
        and not critical
        and fact_report.factual_score_pass
    )
    return result
