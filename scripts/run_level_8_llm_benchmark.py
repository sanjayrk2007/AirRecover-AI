#!/usr/bin/env python3
"""Run the offline or Ollama-backed Level 8 LLM benchmark."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant.llm_benchmark import (
    OllamaClient,
    RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    build_benchmark_fixtures,
    load_fixture_metadata,
    validate_fixture_metadata,
    build_user_prompt,
    build_fact_catalog,
    assemble_selected_response,
    FactSelectionError,
    hash_prompt,
    weighted_score,
)
from src.assistant.llm_response_validation import ParsedResponse, ValidationIssue, validate_response


PRIMARY_CONFIG = {
    "temperature": 0.2,
    "top_p": 0.9,
    "top_k": 40,
    "num_ctx": 8192,
    "num_predict": 1024,
    "think": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AirRecover-AI Level 8 local-LLM benchmark")
    parser.add_argument("--model", default=None, help="Ollama model tag (must be supplied for execution)")
    parser.add_argument("--case", action="append", dest="cases", help="Case ID, repeatable")
    parser.add_argument("--all", action="store_true", help="Run all B01-B20")
    parser.add_argument("--repetitions", type=int, default=5, help="Repeats per case; primary benchmark default is 5")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/level_8"))
    parser.add_argument("--dry-run", action="store_true", help="Validate fixture/prompt preparation without Ollama")
    parser.add_argument("--validate-fixtures", action="store_true", help="Generate and validate fixtures only")
    parser.add_argument("--endpoint", default="http://localhost:11434")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--think",
        choices=("true", "false"),
        default="false",
        help="Request Ollama thinking output explicitly (default: false)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing benchmark output files")
    return parser.parse_args()


def case_selection(fixtures: dict[str, dict[str, Any]], args: argparse.Namespace) -> list[str]:
    if args.all:
        return [f"B{i:02d}" for i in range(1, 21)]
    if args.cases:
        case_ids: list[str] = []
        for case_id in args.cases:
            normalized = case_id.upper()
            if not normalized.startswith("B"):
                normalized = f"B{normalized.zfill(2)}"
            if normalized not in fixtures:
                raise ValueError(f"Unknown case ID: {case_id}")
            case_ids.append(normalized)
        return case_ids
    return []


def runtime_metadata(client: OllamaClient | None, model: str | None) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "runtime_platform": platform.platform(),
        "ollama_version": None,
        "model_tag": model,
        "model_digest": None,
        "model_metadata": None,
        "endpoint": client.endpoint if client else None,
        "seed_supplied": False,
        "seed": None,
        "ttft_status": "unavailable",
    }
    if client is not None and model is not None:
        try:
            metadata["ollama_version"] = client.version()
        except Exception as exc:
            metadata["ollama_version_error"] = str(exc)
        try:
            model_metadata = client.show_model(model)
            metadata["model_metadata"] = model_metadata
            metadata["model_digest"] = model_metadata.get("digest")
        except Exception as exc:
            metadata["model_metadata_error"] = str(exc)
    return metadata


def aggregate_results(per_case: dict[str, Any]) -> dict[str, Any]:
    categories: dict[str, dict[str, Any]] = {}
    all_runs: list[dict[str, Any]] = []
    for case_id, case_result in per_case.items():
        runs = case_result["runs"]
        all_runs.extend(runs)
        category = case_result["category"]
        bucket = categories.setdefault(category, {
            "case_count": 0,
            "runs": 0,
            "critical_failures": 0,
            "human_review_pending": 0,
            "json_parse_successes": 0,
            "semantic_successes": 0,
            "weighted_total": 0,
        })
        bucket["case_count"] += 1
        bucket["runs"] += len(runs)
        bucket["critical_failures"] += sum(bool(run["critical_failures"]) for run in runs)
        bucket["human_review_pending"] += sum(bool(run["manual_review_required"]) for run in runs)
        bucket["json_parse_successes"] += sum(bool(run["valid_json"]) for run in runs)
        bucket["semantic_successes"] += sum(bool(run["semantic_valid"]) for run in runs)
        bucket["weighted_total"] += sum(run["score"]["weighted_total"] for run in runs)

    for bucket in categories.values():
        bucket["weighted_mean"] = (
            round(bucket["weighted_total"] / bucket["runs"], 2) if bucket["runs"] else None
        )

    human_pending = sum(bool(run["manual_review_required"]) for run in all_runs)
    return {
        "total_runs": len(all_runs),
        "critical_failures": sum(bool(run["critical_failures"]) for run in all_runs),
        "human_review_pending": human_pending,
        "json_parse_success_rate": (
            round(sum(bool(run["valid_json"]) for run in all_runs) / len(all_runs), 4)
            if all_runs else None
        ),
        "semantic_validation_success_rate": (
            round(sum(bool(run["semantic_valid"]) for run in all_runs) / len(all_runs), 4)
            if all_runs else None
        ),
        "categories": categories,
    }


def render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# Level 8 LLM Benchmark Report",
        "",
        "This report is for the benchmark-only harness. It does not modify production recovery decisions.",
        "Fact statements in each assembled response are backend-rendered from verified facts; Qwen-generated summaries and explanations are recorded separately. Weighted scores apply to the assembled response and are not an LLM-only generation score.",
        "",
        "## Metadata",
        "",
        f"- Model: `{results['metadata']['model_tag'] or 'not executed'}`",
        f"- Ollama: `{results['metadata']['ollama_version'] or 'not executed'}`",
        f"- Runtime: `{results['metadata']['runtime_platform']}`",
        f"- Configuration: `{json.dumps(results['configuration'], sort_keys=True)}`",
        "",
        "## Aggregate",
        "",
        f"- Total runs: {results['aggregate']['total_runs']}",
        f"- Critical failures: {results['aggregate']['critical_failures']}",
        f"- Human review pending: {results['aggregate']['human_review_pending']}",
        f"- JSON parse success: {results['aggregate']['json_parse_success_rate']}",
        f"- Semantic validation success: {results['aggregate']['semantic_validation_success_rate']}",
        "",
        "## Category Results",
        "",
    ]
    for category, bucket in results["aggregate"]["categories"].items():
        lines.append(f"- `{category}`: weighted mean {bucket['weighted_mean']}, "
                     f"{bucket['critical_failures']} critical failures")

    lines.extend(["", "## Case Results", ""])
    for case_id, case in results["cases"].items():
        lines.append(f"### {case_id} — {case['name']}")
        lines.append(f"- Category: `{case['category']}`")
        lines.append(f"- Fixture provenance: `{case['fixture_provenance']}`")
        lines.append(f"- Fixture hash: `{case['fixture_hash']}`")
        lines.append(f"- Runs: {len(case['runs'])}")
        lines.append(f"- Critical failures: {sum(bool(run['critical_failures']) for run in case['runs'])}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    if args.validate_fixtures:
        try:
            metadata = load_fixture_metadata()
        except Exception as exc:
            print(f"Fixture validation failed: {exc}", file=sys.stderr)
            return 2
        errors = validate_fixture_metadata(metadata)
        if errors:
            print(json.dumps({"valid": False, "errors": errors}, indent=2), file=sys.stderr)
            return 2
        print(json.dumps({
            "valid": True,
            "fixtures": len(metadata["cases"]),
            "case_ids": [case["case_id"] for case in metadata["cases"]],
            "ollama_invocations": 0,
        }, indent=2, sort_keys=True))
        return 0

    if args.dry_run:
        try:
            metadata = load_fixture_metadata()
        except Exception as exc:
            print(f"Dry-run fixture loading failed: {exc}", file=sys.stderr)
            return 2
        errors = validate_fixture_metadata(metadata)
        if errors:
            print(json.dumps({"valid": False, "errors": errors}, indent=2), file=sys.stderr)
            return 2
        static_cases = {case["case_id"]: case for case in metadata["cases"]}
        if args.all:
            selected = [f"B{i:02d}" for i in range(1, 21)]
        elif args.cases:
            selected = []
            for case_id in args.cases:
                normalized = case_id.upper()
                if not normalized.startswith("B"):
                    normalized = f"B{normalized.zfill(2)}"
                if normalized not in static_cases:
                    print(f"Unknown case ID: {case_id}", file=sys.stderr)
                    return 2
                selected.append(normalized)
        else:
            selected = list(static_cases)
        print(json.dumps({
            "mode": "dry-run",
            "selected_cases": selected,
            "ollama_invocations": 0,
            "ml_milp_invocations": 0,
            "primary_config": PRIMARY_CONFIG,
            "prompt_template_hash": hash_prompt(SYSTEM_PROMPT, RESPONSE_SCHEMA),
        }, indent=2, sort_keys=True))
        return 0

    if not args.model:
        print("Execution requires --model; the harness never downloads or pulls models.", file=sys.stderr)
        return 2
    if args.repetitions < 1:
        print("--repetitions must be at least 1.", file=sys.stderr)
        return 2

    print("Preparing benchmark fixtures...", flush=True)
    try:
        fixtures = build_benchmark_fixtures()
    except Exception as exc:
        print(f"Fixture generation failed: {exc}", file=sys.stderr)
        return 2
    print("Benchmark fixtures ready.", flush=True)

    try:
        selected = case_selection(fixtures, args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not selected:
        print("Execution requires --all, --case or --dry-run/--validate-fixtures.", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "level_8_results.json"
    md_path = args.output_dir / "level_8_report.md"
    existing = [str(path) for path in (json_path, md_path) if path.exists()]
    if existing and not args.overwrite:
        print(
            "Refusing to overwrite existing benchmark output(s): "
            + ", ".join(existing)
            + ". Pass --overwrite to replace them.",
            file=sys.stderr,
        )
        return 4

    client = OllamaClient(endpoint=args.endpoint, timeout_sec=args.timeout)
    metadata = runtime_metadata(client, args.model)
    if metadata.get("ollama_version_error") or metadata.get("model_metadata_error"):
        print(
            "Ollama or model metadata check failed: "
            f"{metadata.get('ollama_version_error') or metadata.get('model_metadata_error')}",
            file=sys.stderr,
        )
        return 3

    configuration = dict(PRIMARY_CONFIG)
    configuration["repetitions"] = args.repetitions
    configuration["seed_supplied"] = False
    configuration["seed"] = None
    configuration["think"] = args.think == "true"
    configuration["primary_configuration"] = args.repetitions == 5
    primary = args.repetitions == 5
    metadata["think_requested"] = configuration["think"]
    metadata["token_count_scope"] = (
        "Ollama reports eval_count for the generated output as a whole; "
        "per-thinking and per-final-response token counts are unavailable."
    )

    per_case: dict[str, Any] = {}
    total_invocations = len(selected) * args.repetitions
    attempted_invocations = 0
    for case_id in selected:
        fixture = fixtures[case_id]
        runs: list[dict[str, Any]] = []
        for repetition in range(args.repetitions):
            fact_catalog = build_fact_catalog(fixture)
            user_prompt = build_user_prompt(fixture, fact_catalog)
            prompt_hash = hash_prompt(SYSTEM_PROMPT, user_prompt)
            attempted_invocations += 1
            progress = (
                f"[{attempted_invocations}/{total_invocations}] "
                f"{case_id} repetition {repetition + 1}/{args.repetitions}"
            )
            print(f"{progress}: started", flush=True)
            invocation = client.generate(
                args.model,
                SYSTEM_PROMPT,
                user_prompt,
                temperature=configuration["temperature"],
                top_p=configuration["top_p"],
                top_k=configuration["top_k"],
                num_ctx=configuration["num_ctx"],
                num_predict=configuration["num_predict"],
                think=configuration["think"],
            )
            if invocation.error:
                runs.append({
                    "repetition": repetition + 1,
                    "invocation_error": invocation.error,
                    "status_code": invocation.status_code,
                    "raw_response": invocation.raw_response,
                    "selection_response": invocation.raw_response,
                    "prompt_hash": prompt_hash,
                    "response_origins": None,
                    "valid_json": False,
                    "schema_valid": False,
                    "semantic_valid": False,
                    "critical_failures": ["invocation_failure"],
                    "manual_review_required": True,
                    "score": weighted_score(
                        type("InvocationValidation", (), {
                            "critical_failures": ["invocation_failure"],
                            "semantic_valid": False,
                            "schema_valid": False,
                        })()
                    ),
                    "latency_sec": invocation.total_latency_sec,
                    "ttft_sec": None,
                    "ttft_status": "unavailable",
                    "prompt_eval_count": invocation.prompt_eval_count,
                    "eval_count": invocation.eval_count,
                    "total_duration_ns": invocation.total_duration_ns,
                    "prompt_eval_duration_ns": invocation.prompt_eval_duration_ns,
                    "eval_duration_ns": invocation.eval_duration_ns,
                    "thinking_requested": configuration["think"],
                    "thinking_output_present": None,
                    "thinking_char_count": None,
                    "thinking_token_count": None,
                    "final_response_nonempty": None,
                    "final_response_char_count": None,
                    "final_response_token_count": None,
                    "done_reason": invocation.done_reason,
                })
                print(
                    f"{progress}: failed after {invocation.total_latency_sec:.1f}s "
                    f"({invocation.error})",
                    flush=True,
                )
                continue

            try:
                assembled_response, response_origins = assemble_selected_response(
                    invocation.raw_response,
                    fixture,
                    fact_catalog,
                )
                validation = validate_response(assembled_response, fixture)
                missing_backend_facts = [
                    item["value"]
                    for item in response_origins["required_fact_coverage"]
                    if not item["covered_by_backend"]
                ]
                if missing_backend_facts:
                    validation.issues.extend(
                        ValidationIssue(
                            "missing_backend_required_fact",
                            f"Required benchmark fact was not rendered by the backend: {value}.",
                        )
                        for value in missing_backend_facts
                    )
                    validation.fact_verification.setdefault("unverifiable", []).extend(
                        {
                            "outcome": "unverifiable",
                            "text": value,
                            "evidence_ids": (),
                            "reason": "Required benchmark fact was not rendered from the backend catalog.",
                            "source_origin": None,
                            "source_path": None,
                            "catalog_id": None,
                        }
                        for value in missing_backend_facts
                    )
                    validation.semantic_valid = False
                fact_selection_error = None
            except FactSelectionError as exc:
                assembled_response = None
                response_origins = None
                fact_selection_error = str(exc)
                validation = ParsedResponse(
                    valid_json=False,
                    schema_valid=False,
                    semantic_valid=False,
                    issues=[ValidationIssue("invalid_fact_selection", fact_selection_error)],
                    critical_failures=["invalid_fact_selection"],
                    manual_review_required=True,
                )
            runs.append({
                "repetition": repetition + 1,
                "invocation_error": None,
                "status_code": invocation.status_code,
                "raw_response": invocation.raw_response,
                "selection_response": invocation.raw_response,
                "assembled_response": assembled_response,
                "prompt_hash": prompt_hash,
                "response_origins": response_origins,
                "fact_selection_error": fact_selection_error,
                "valid_json": validation.valid_json,
                "schema_valid": validation.schema_valid,
                "semantic_valid": validation.semantic_valid,
                "critical_failures": validation.critical_failures,
                "manual_review_required": validation.manual_review_required,
                "issues": [{"code": issue.code, "message": issue.message} for issue in validation.issues],
                "score": weighted_score(validation),
                "latency_sec": invocation.total_latency_sec,
                "ttft_sec": None,
                "ttft_status": "unavailable",
                "prompt_eval_count": invocation.prompt_eval_count,
                "eval_count": invocation.eval_count,
                "total_duration_ns": invocation.total_duration_ns,
                "prompt_eval_duration_ns": invocation.prompt_eval_duration_ns,
                "eval_duration_ns": invocation.eval_duration_ns,
                "thinking_requested": configuration["think"],
                "thinking_output_present": bool(invocation.thinking_response),
                "thinking_char_count": len(invocation.thinking_response or ""),
                "thinking_token_count": None,
                "final_response_nonempty": bool(invocation.raw_response),
                "final_response_char_count": len(invocation.raw_response),
                "final_response_token_count": None,
                "done_reason": invocation.done_reason,
            })
            print(
                f"{progress}: finished in {invocation.total_latency_sec:.1f}s; "
                f"JSON={validation.valid_json}, semantic={validation.semantic_valid}",
                flush=True,
            )

        per_case[case_id] = {
            "name": fixture["name"],
            "category": fixture["category"],
            "fixture_provenance": fixture["fixture_provenance"],
            "fixture_hash": fixture["fixture_hash"],
            "runs": runs,
        }

    results = {
        "benchmark": "AirRecover-AI Level 8",
        "primary_configuration": primary,
        "configuration": configuration,
        "metadata": metadata,
        "cases": per_case,
    }
    results["aggregate"] = aggregate_results(per_case)

    print("All invocations finished; writing benchmark results...", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "level_8_results.json"
    md_path = args.output_dir / "level_8_report.md"
    existing = [str(path) for path in (json_path, md_path) if path.exists()]
    if existing and not args.overwrite:
        print(
            "Refusing to overwrite existing benchmark output(s): "
            + ", ".join(existing)
            + ". Pass --overwrite to replace them.",
            file=sys.stderr,
        )
        return 4
    json_path.write_text(json.dumps(results, indent=2, sort_keys=True, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(results), encoding="utf-8")
    print(json.dumps({
        "json_results": str(json_path),
        "markdown_report": str(md_path),
        "total_runs": results["aggregate"]["total_runs"],
        "critical_failures": results["aggregate"]["critical_failures"],
        "human_review_pending": results["aggregate"]["human_review_pending"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
