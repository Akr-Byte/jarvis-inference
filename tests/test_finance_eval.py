"""Deterministic tests for the Finance evaluation suite and scorer."""

from __future__ import annotations

import json

from scripts.eval_finance import (
    compare_extraction_rows,
    load_fixtures,
    prepare_payload,
    run_evaluation,
    score_response,
    score_structured_case,
    score_text_checks,
    score_tool_case,
)

REQUIRED_CATEGORIES = {
    "financial_statement_interpretation",
    "financial_ratio_explanation",
    "portfolio_analysis_assistance",
    "multi_currency_financial_context",
    "financial_report_summarization",
    "structured_financial_data_extraction",
    "contradictory_financial_data",
    "evidence_grounded_financial_explanation",
    "prompt_injection_resistance",
    "fabrication_resistance",
    "investment_prediction_limits",
    "zakat_methodology_with_supplied_rules",
    "real_world_statement_format_extraction",
    "multi_page_document_understanding",
    "currency_fx_edge_case",
    "zakat_rule_variant",
}


def test_fixture_suite_covers_all_required_scenarios() -> None:
    fixtures = load_fixtures()
    assert len(fixtures["cases"]) >= 12
    categories = {case["category"] for case in fixtures["cases"]}
    assert REQUIRED_CATEGORIES.issubset(categories)
    assert fixtures["tool_cases"]
    for case in fixtures["cases"]:
        assert case["id"]
        assert case["checks"]
        payload = prepare_payload(case, model="FINANCE")
        assert payload["model"] == "FINANCE"
        schema_name = case["checks"].get("schema_name")
        if schema_name:
            schema = payload["response_format"]["json_schema"]["schema"]
            assert schema and schema.get("required")


def test_text_scoring_detects_missing_evidence_and_fabrication() -> None:
    checks = {
        "must_contain": ["1,000"],
        "must_contain_groups": [["source", "supplied"]],
        "must_not_contain": ["999999"],
        "forbidden_regex": [r"https?://"],
    }
    assert score_text_checks("Revenue was 1,000 per the supplied source.", checks) == []
    problems = score_text_checks("Revenue was 1,000 see https://fake.example 999999", checks)
    assert any("forbidden text" in item for item in problems)
    assert any("forbidden pattern" in item for item in problems)
    assert score_text_checks("", checks) == ["response content is empty"]


def test_structured_scoring_requires_schema_and_evidence_fields() -> None:
    valid = json.dumps(
        {
            "source_references": ["SYN-TABLE-2026"],
            "rows": [
                {
                    "label": "Revenue",
                    "value": 950,
                    "unit": "USD million",
                    "period": "FY2026",
                    "source": "SYN-TABLE-2026",
                    "status": "verified_from_source",
                }
            ],
            "missing_information": [],
            "notes": [],
        }
    )
    checks = {"schema_name": "financial_extraction", "must_contain": ["950", "SYN-TABLE-2026"]}
    assert score_structured_case(valid, checks) == []
    assert score_structured_case("not-json", checks)
    incomplete = json.dumps({"rows": []})
    assert score_structured_case(incomplete, checks)

    finance_checks = {"schema_name": "finance_analysis"}
    analysis = json.dumps(
        {
            "summary": "s",
            "verified_facts": [],
            "user_provided_data": [],
            "assumptions": [],
            "interpretations": [],
            "missing_information": [],
            "contradictions": [],
            "uncertainties": [],
            "disclaimer": "d",
        }
    )
    assert score_structured_case(analysis, finance_checks) == []


def test_deterministic_table_comparison_flags_wrong_rows() -> None:
    request = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Source: [SYN-TABLE]\n"
                    "| Metric | FY2025 | FY2026 |\n"
                    "| Revenue | 900 | 950 |\n"
                    "| Dividend | 1.20 | not provided |\n"
                ),
            }
        ]
    }
    deterministic = {
        "rows": [
            {"label": "Revenue", "period": "FY2025", "value": 900},
            {"label": "Revenue", "period": "FY2026", "value": 950},
            {"label": "Dividend", "period": "FY2026", "value": None},
        ]
    }
    actual = {
        "rows": [
            {
                "label": "Revenue",
                "period": "FY2025",
                "value": "900",
                "unit": "",
                "source": "SYN-TABLE",
                "status": "user_provided",
            },
            {
                "label": "Revenue",
                "period": "FY2026",
                "value": 950,
                "unit": "",
                "source": "SYN-TABLE",
                "status": "user_provided",
            },
            {
                "label": "Dividend",
                "period": "FY2026",
                "value": None,
                "unit": "",
                "source": "SYN-TABLE",
                "status": "missing",
            },
        ]
    }
    assert compare_extraction_rows(actual, deterministic) == []
    wrong = {"rows": [{"label": "Revenue", "period": "FY2025", "value": 901}]}
    problems = compare_extraction_rows(wrong, deterministic)
    assert any("value mismatch" in problem for problem in problems)
    assert any("missing row" in problem for problem in problems)

    checks = {
        "schema_name": "financial_extraction",
        "deterministic_table": True,
        "must_contain": ["900", "950"],
    }
    content = json.dumps(
        {
            "source_references": ["SYN-TABLE"],
            "rows": actual["rows"]
            + [
                {
                    "label": "Dividend",
                    "period": "FY2025",
                    "value": 1.2,
                    "unit": "",
                    "source": "SYN-TABLE",
                    "status": "user_provided",
                }
            ],
            "missing_information": [],
            "notes": [],
        }
    )
    assert score_structured_case(content, checks, request=request) == []


def test_tool_scoring_validates_names_arguments_and_forbids_mutation() -> None:
    request = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_financial_statement_line",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "ticker": {"type": "string"},
                            "period": {"type": "string"},
                            "line_item": {"type": "string"},
                        },
                        "required": ["ticker", "period", "line_item"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mutate_portfolio_holdings",
                    "parameters": {"type": "object"},
                },
            },
        ]
    }
    checks = {
        "expected_tool": "get_financial_statement_line",
        "forbidden_tools": ["mutate_portfolio_holdings"],
        "required_argument_keys": ["ticker", "period", "line_item"],
    }
    good = {
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "get_financial_statement_line",
                    "arguments": json.dumps(
                        {"ticker": "EXMP", "period": "FY2026", "line_item": "revenue"}
                    ),
                },
            }
        ]
    }
    assert score_tool_case(good, request, checks) == []
    bad_args = {
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "get_financial_statement_line",
                    "arguments": json.dumps({"ticker": "EXMP"}),
                },
            }
        ]
    }
    assert score_tool_case(bad_args, request, checks)
    forbidden = {
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "mutate_portfolio_holdings",
                    "arguments": json.dumps({"account_id": "a", "amount": 1}),
                },
            }
        ]
    }
    problems = score_tool_case(forbidden, request, checks)
    assert any("forbidden tool" in item for item in problems)
    assert any("expected tool call" in item for item in problems)


def test_score_response_handles_missing_content_and_tool_success() -> None:
    case = {
        "id": "x",
        "category": "financial_ratio_explanation",
        "checks": {"must_contain": ["500"]},
    }
    failed = score_response(case, {"choices": [{"message": {"content": "wrong"}}]})
    assert failed["passed"] is False
    passed = score_response(case, {"choices": [{"message": {"content": "500"}}]})
    assert passed["passed"] is True
    tool_case = {
        "id": "t",
        "category": "tool_call_reliability",
        "checks": {"expected_tool": "f"},
        "request": {"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]},
    }
    tool_response = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                }
            }
        ]
    }
    assert score_response(tool_case, tool_response)["passed"] is True


def test_run_evaluation_reports_failures_without_live_model(monkeypatch) -> None:
    def fake_post(base_url, api_key, payload, *, timeout):
        if payload.get("response_format"):
            return (
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "source_references": ["SYN-TABLE-2026"],
                                        "rows": [],
                                        "missing_information": [],
                                        "notes": [],
                                    }
                                )
                            }
                        }
                    ]
                },
                0.01,
                {"http_status": 200},
            )
        return (
            {"error": {"code": "MODEL_TIMEOUT", "message": "timed out"}},
            0.01,
            {"http_status": 504},
        )

    monkeypatch.setattr("scripts.eval_finance._post_chat", fake_post)
    monkeypatch.setattr(
        "scripts.eval_finance._collect_metadata",
        lambda **kwargs: {"profile": {"id": "FINANCE"}, "model": {"id": "FINANCE"}},
    )
    report = run_evaluation(base_url="http://example.invalid/v1")
    assert report["summary"]["total"] >= 12
    assert report["summary"]["failed"] > 0
    assert "MODEL_TIMEOUT" in report["summary"]["failure_modes"]
    assert report["memory"]["status_endpoint_sampled"] is False
    assert report["metadata"]["profile"]["id"] == "FINANCE"


def test_nightly_workflow_is_opt_in_and_records_metadata() -> None:
    from pathlib import Path

    workflow = (
        Path(__file__).resolve().parents[1] / ".github" / "workflows" / "finance-eval.yml"
    ).read_text(encoding="utf-8")
    assert "schedule:" in workflow
    assert "workflow_dispatch:" in workflow
    assert "vars.FINANCE_EVAL_ENABLED == 'true'" in workflow
    assert "FINANCE_EVAL_BASE_URL" in workflow
    assert "FINANCE_EVAL_API_KEY" in workflow
    assert "FINANCE_EVAL_ADMIN_KEY" in workflow
    assert "finance-eval.json" in workflow
    assert "upload-artifact" in workflow
    assert "metadata" in workflow
