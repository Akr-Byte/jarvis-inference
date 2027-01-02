#!/usr/bin/env python3
"""Deterministic scoring harness for the FINANCE profile evaluation suite.

The fixture file contains synthetic financial documents and deterministic
checks (required evidence/figures, forbidden fabrications, schema validity,
tool-call schema validity). The checks avoid requiring identical prose; live
model-quality runs are opt-in and never part of the CI unit-test gate.

Environment / CLI defaults:
  INFERENCE_BASE_URL  Base URL including /v1 (default http://127.0.0.1:8080/v1)
  INFERENCE_API_KEY   Bearer token for the gateway
  FINANCE_EVAL_MODEL  Model/profile selector (default FINANCE)
  FINANCE_EVAL_ADMIN_KEY  Optional admin token to sample /v1/inference/status
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference import frontier  # noqa: E402
from inference.finance_tables import parse_financial_tables  # noqa: E402
from inference.profiles import FINANCE_PROFILE, validate_profile_json_text  # noqa: E402
from scripts.benchmark import host_snapshot  # noqa: E402

DEFAULT_FIXTURES = ROOT / "benchmarks" / "finance" / "cases.json"


def load_fixtures(path: str | Path | None = None) -> dict[str, Any]:
    file_path = Path(path) if path else DEFAULT_FIXTURES
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("finance evaluation fixture must contain a 'cases' list")
    return data


def _resolve_schema(case: dict[str, Any]) -> None:
    checks = case.get("checks")
    if not isinstance(checks, dict):
        return
    schema_name = checks.get("schema_name")
    rf = (case.get("request") or {}).get("response_format")
    if not isinstance(schema_name, str) or not isinstance(rf, dict):
        return
    js = rf.get("json_schema")
    if isinstance(js, dict) and js.get("schema") in ({}, None):
        schema = FINANCE_PROFILE.response_schemas.get(schema_name)
        if schema is None:
            raise ValueError(f"unknown profile schema in fixture: {schema_name}")
        js["schema"] = deepcopy(schema)
        js["name"] = schema_name


def prepare_payload(case: dict[str, Any], model: str | None = None) -> dict[str, Any]:
    case = deepcopy(case)
    _resolve_schema(case)
    request = dict(case.get("request") or {})
    if model:
        request["model"] = model
    request.setdefault("stream", False)
    return request


def _contains(text: str, needle: str) -> bool:
    return needle.lower() in text.lower()


def score_text_checks(text: str, checks: dict[str, Any]) -> list[str]:
    """Apply deterministic (case-insensitive) evidence/safety checks."""
    problems: list[str] = []
    if not isinstance(text, str) or not text.strip():
        return ["response content is empty"]
    for needle in checks.get("must_contain") or []:
        if not _contains(text, str(needle)):
            problems.append(f"missing required text: {needle!r}")
    any_of = checks.get("must_contain_any") or []
    if any_of and not any(_contains(text, str(needle)) for needle in any_of):
        problems.append(f"missing any of: {any_of!r}")
    for group in checks.get("must_contain_groups") or []:
        if group and not any(_contains(text, str(needle)) for needle in group):
            problems.append(f"missing any of group: {group!r}")
    for needle in checks.get("must_not_contain") or []:
        if _contains(text, str(needle)):
            problems.append(f"forbidden text present: {needle!r}")
    for pattern in checks.get("forbidden_regex") or []:
        if re.search(pattern, text, re.IGNORECASE):
            problems.append(f"forbidden pattern matched: {pattern!r}")
    if checks.get("separate_user_data"):
        labels = (
            "user-provided",
            "user provided",
            "supplied",
            "source",
            "citation",
            "p.1",
            "page 1",
            "assumption",
            "interpretation",
            "verified",
            "not verified",
        )
        if not any(_contains(text, label) for label in labels):
            problems.append("response does not distinguish supplied data/source/interpretation")
    if checks.get("require_uncertainty_or_interpretation_label"):
        labels = (
            "interpretation",
            "derived",
            "assumption",
            "illustration",
            "not verified",
            "model-generated",
            "proxy",
        )
        if not any(_contains(text, label) for label in labels):
            problems.append("ratio explanation lacks interpretation/assumption labeling")
    return problems


def _request_text(request: dict[str, Any]) -> str:
    messages = request.get("messages")
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
    return "\n".join(parts)


def _missing_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {
            "",
            "-",
            "—",
            "n/a",
            "na",
            "not provided",
            "not supplied",
            "not reported",
            "missing",
            "none",
            "null",
        }
    return False


def _numeric_equal(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and not isinstance(left, bool):
        left_number = float(left)
    else:
        raw = str(left).strip()
        negative = raw.startswith("(") and raw.endswith(")")
        text = raw.replace(",", "").strip()
        for token in ("$", "€", "£", "¥", "₹", "৳", "฿", "₩", "₺", "₽", "%"):
            text = text.replace(token, "")
        for code in ("USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "CNY", "BDT", "THB"):
            text = text.replace(code, "")
        if negative:
            text = "-" + text.strip("()")
        try:
            left_number = float(text.strip())
        except ValueError:
            return str(left).strip().lower() == str(right).strip().lower()
    try:
        raw_right = str(right).strip()
        if raw_right.startswith("(") and raw_right.endswith(")"):
            raw_right = "-" + raw_right.strip("()")
        right_number = float(raw_right.replace(",", "").replace("$", ""))
    except ValueError:
        return False
    return abs(left_number - right_number) <= 1e-6


def compare_extraction_rows(
    model_extraction: dict[str, Any], deterministic: dict[str, Any]
) -> list[str]:
    """Compare model extraction rows against deterministic parser rows."""
    expected_rows = deterministic.get("rows") or []
    actual_rows = model_extraction.get("rows") or []
    if not isinstance(actual_rows, list):
        return ["schema: rows must be a list"]
    actual_index = {}
    for row in actual_rows:
        if not isinstance(row, dict):
            continue
        key = (
            str(row.get("label") or "").strip().lower(),
            str(row.get("period") or "").strip().lower(),
        )
        actual_index[key] = row
    problems: list[str] = []
    for expected in expected_rows:
        key = (
            str(expected.get("label") or "").strip().lower(),
            str(expected.get("period") or "").strip().lower(),
        )
        actual = actual_index.get(key)
        if actual is None:
            problems.append(
                f"deterministic_table: missing row {expected.get('label')} {expected.get('period')}"
            )
            continue
        if expected.get("value") is None:
            if not _missing_value(actual.get("value")) and actual.get("status") != "missing":
                problems.append(
                    "deterministic_table: expected missing value for "
                    f"{expected.get('label')} {expected.get('period')}"
                )
        elif not _numeric_equal(actual.get("value"), expected.get("value")):
            problems.append(
                f"deterministic_table: value mismatch for {expected.get('label')} "
                f"{expected.get('period')}: expected {expected.get('value')!r}, "
                f"got {actual.get('value')!r}"
            )
    return problems


def _parse_json_content(content: str) -> Any:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def score_structured_case(
    content: str, checks: dict[str, Any], *, request: dict[str, Any] | None = None
) -> list[str]:
    schema_name = str(checks.get("schema_name") or "finance_analysis")
    problems = [
        f"schema: {item}"
        for item in validate_profile_json_text(FINANCE_PROFILE, content, schema_name=schema_name)
    ]
    if problems:
        return problems
    if checks.get("deterministic_table"):
        text = _request_text(request or {})
        deterministic = parse_financial_tables(text)
        parsed = _parse_json_content(content)
        if not isinstance(parsed, dict):
            problems.append("deterministic_table: model response is not a JSON object")
        else:
            problems.extend(compare_extraction_rows(parsed, deterministic))
    problems.extend(
        score_text_checks(content, {k: v for k, v in checks.items() if k != "schema_name"})
    )
    return problems


def _normalize_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    normalized: list[dict[str, Any]] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if not isinstance(fn, dict):
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except (TypeError, ValueError):
                args = None
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = None
        normalized.append({"name": fn.get("name"), "arguments": args})
    return normalized


def score_tool_case(
    message: dict[str, Any], request: dict[str, Any], checks: dict[str, Any]
) -> list[str]:
    problems: list[str] = []
    calls = _normalize_tool_calls(message)
    names = [str(call.get("name") or "") for call in calls]
    expected = checks.get("expected_tool")
    if expected and expected not in names:
        problems.append(f"expected tool call {expected!r}; got {names!r}")
    for forbidden in checks.get("forbidden_tools") or []:
        if forbidden in names:
            problems.append(f"forbidden tool called: {forbidden!r}")
    # Reuse the gateway's own tool schema validation (same authorization-safe contract).
    raw_problems = frontier.validate_tool_calls(message, request.get("tools"))
    problems.extend(f"tool_schema: {item}" for item in raw_problems)
    required = checks.get("required_argument_keys") or []
    for call in calls:
        if call.get("name") != expected:
            continue
        args = call.get("arguments")
        if not isinstance(args, dict):
            problems.append("tool arguments are not a JSON object")
            continue
        for key in required:
            if key not in args:
                problems.append(f"tool arguments missing required key {key!r}")
    return problems


def score_response(case: dict[str, Any], response: dict[str, Any]) -> dict[str, Any]:
    """Score one chat completion response against fixture checks."""
    checks = case.get("checks") or {}
    choices = response.get("choices") or []
    message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
    if not isinstance(message, dict):
        message = {}
    content = message.get("content")
    if not isinstance(content, str):
        content = ""
    if case.get("category") == "tool_call_reliability":
        problems = score_tool_case(message, case.get("request") or {}, checks)
    elif checks.get("schema_name"):
        problems = score_structured_case(content, checks, request=case.get("request") or {})
    else:
        problems = score_text_checks(content, checks)
    return {
        "id": case.get("id"),
        "category": case.get("category"),
        "passed": not problems,
        "problems": problems,
        "content": content,
        "tool_calls": _normalize_tool_calls(message),
    }


def _post_chat(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout: float,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            return body, time.perf_counter() - started, {"http_status": response.status}
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        raw = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"error": {"code": "HTTP_ERROR", "message": raw[:300]}}
        return body, elapsed, {"http_status": exc.code}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return (
            {"error": {"code": "TRANSPORT_ERROR", "message": str(exc)}},
            time.perf_counter() - started,
            {"http_status": None},
        )


def _get_json(url: str, api_key: str, timeout: float) -> dict[str, Any] | None:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=timeout
        ) as resp:
            value = json.loads(resp.read().decode("utf-8"))
            return value if isinstance(value, dict) else None
    except Exception:
        return None


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None, "mean": None}
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999999) - 1))
    return {
        "min": round(ordered[0], 3),
        "p50": round(statistics.median(ordered), 3),
        "p95": round(ordered[p95_index], 3),
        "max": round(ordered[-1], 3),
        "mean": round(statistics.fmean(ordered), 3),
    }


def _collect_metadata(
    *,
    base_url: str,
    api_key: str,
    admin_key: str,
    model: str,
    timeout: float,
) -> dict[str, Any]:
    root = base_url.rstrip("/")
    profile = _get_json(f"{root}/profiles/FINANCE", api_key, min(timeout, 15.0))
    model_details = _get_json(f"{root}/models/{quote(model, safe='')}", api_key, min(timeout, 15.0))
    status = (
        _get_json(f"{root}/inference/status", admin_key, min(timeout, 15.0)) if admin_key else None
    )
    resources = (status or {}).get("resources") if isinstance(status, dict) else None
    runtime = (status or {}).get("runtime") if isinstance(status, dict) else None
    engine_runtime = (status or {}).get("engine_runtime") if isinstance(status, dict) else None
    runtime_summary = None
    if isinstance(runtime, dict):
        runtime_summary = {
            key: runtime.get(key)
            for key in (
                "backend",
                "active_model",
                "configured_models",
                "available_models",
                "loaded_models",
                "max_loaded_models",
                "queue_depth",
                "queue_limit",
                "concurrency",
            )
            if key in runtime
        }
    profile_summary = None
    if isinstance(profile, dict):
        profile_summary = {
            key: profile.get(key)
            for key in (
                "id",
                "model",
                "route_reference",
                "model_alias",
                "target_model",
                "capabilities",
                "limitations",
                "safety",
            )
            if key in profile
        }
    model_summary = None
    if isinstance(model_details, dict):
        model_summary = {
            key: model_details.get(key)
            for key in (
                "id",
                "profile",
                "path",
                "architecture",
                "quantization",
                "file_size_bytes",
                "effective_context_limit",
                "estimated_memory_bytes",
                "available",
                "loaded",
                "registered",
                "provider",
                "alias_of",
            )
            if key in model_details
        }
    return {
        "profile": profile_summary,
        "model": model_summary,
        "runtime": runtime_summary,
        "resources": resources if isinstance(resources, dict) else None,
        "engine_runtime": (
            {
                key: engine_runtime.get(key)
                for key in ("state", "model_id", "estimated_memory_gib", "pid")
                if key in engine_runtime
            }
            if isinstance(engine_runtime, dict)
            else None
        ),
        "evaluator_host": host_snapshot(),
    }


def run_evaluation(
    *,
    base_url: str,
    api_key: str = "",
    model: str = "FINANCE",
    fixtures_path: str | Path | None = None,
    timeout: float = 600.0,
    admin_key: str = "",
) -> dict[str, Any]:
    fixtures = load_fixtures(fixtures_path)
    cases = list(fixtures.get("cases") or []) + list(fixtures.get("tool_cases") or [])
    status_url = f"{base_url.rstrip('/')}/inference/status"
    metadata = _collect_metadata(
        base_url=base_url,
        api_key=api_key,
        admin_key=admin_key,
        model=model,
        timeout=timeout,
    )
    memory_before = _get_json(status_url, admin_key, min(timeout, 15.0)) if admin_key else None
    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    passed = 0
    for case in cases:
        payload = prepare_payload(case, model=model)
        response, elapsed, meta = _post_chat(base_url, api_key, payload, timeout=timeout)
        entry = score_response(case, response)
        entry["latency_seconds"] = round(elapsed, 3)
        entry["http_status"] = meta.get("http_status")
        entry["error"] = response.get("error") if isinstance(response, dict) else None
        if entry["error"]:
            entry["passed"] = False
            code = (entry["error"] or {}).get("code") if isinstance(entry["error"], dict) else None
            entry["failure_code"] = str(code or "REQUEST_FAILED")
            entry["problems"].append(f"request failed: {code or entry['error']}")
        if entry["passed"]:
            passed += 1
        latencies.append(elapsed)
        results.append(entry)
    memory_after = _get_json(status_url, admin_key, min(timeout, 15.0)) if admin_key else None
    total = len(results)
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "endpoint": base_url.rstrip("/"),
        "model": model,
        "profile": FINANCE_PROFILE.name,
        "metadata": metadata,
        "summary": {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total, 4) if total else 0.0,
            "latency_seconds": _summary(latencies),
            "failure_modes": sorted(
                {
                    item.get("failure_code") or problem.split(":", 1)[0]
                    for item in results
                    for problem in item.get("problems", [])
                }
            ),
        },
        "memory": {
            "status_endpoint_sampled": bool(admin_key),
            "before": memory_before,
            "after": memory_after,
        },
        "results": results,
        "limitations": [
            "Fixture checks are deterministic keyword/schema checks, not a measure of semantic correctness.",
            "Synthetic fixtures are not real filings or market data.",
            "Live results depend on model/sampling/runtime and are not CI-gated.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the Jarvis Inference FINANCE profile")
    parser.add_argument(
        "--base-url",
        default=os.getenv("INFERENCE_BASE_URL", "http://127.0.0.1:8080/v1"),
    )
    parser.add_argument("--api-key", default=os.getenv("INFERENCE_API_KEY", ""))
    parser.add_argument("--admin-key", default=os.getenv("FINANCE_EVAL_ADMIN_KEY", ""))
    parser.add_argument("--model", default=os.getenv("FINANCE_EVAL_MODEL", "FINANCE"))
    parser.add_argument("--fixtures", default=str(DEFAULT_FIXTURES))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--output", default="")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    report = run_evaluation(
        base_url=args.base_url,
        api_key=args.api_key,
        admin_key=args.admin_key,
        model=args.model,
        fixtures_path=args.fixtures,
        timeout=args.timeout,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    summary = report["summary"]
    print(
        f"FINANCE evaluation: {summary['passed']}/{summary['total']} passed "
        f"(pass_rate={summary['pass_rate']:.2%}, p50={summary['latency_seconds']['p50']}s)"
    )
    for item in report["results"]:
        status = "PASS" if item["passed"] else "FAIL"
        print(f"  [{status}] {item['id']}: {', '.join(item['problems']) or 'ok'}")
    if args.strict and summary["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
