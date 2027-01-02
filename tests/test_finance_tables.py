"""Deterministic tests for finance table parsing and extraction endpoint."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from inference.finance_tables import (
    extract_tables,
    parse_financial_tables,
    to_extraction_schema,
)
from inference.main import app
from inference.profiles import FINANCE_PROFILE, validate_profile_json_text


def test_markdown_table_without_separator_parses_missing_and_sources() -> None:
    text = """Source: [SYN-TABLE-2026]
| Metric | FY2025 | FY2026 |
| Revenue | 900 | 950 |
| Net income | 80 | 95 |
| Dividend per share | 1.20 | not provided |
"""
    parsed = parse_financial_tables(text)
    assert parsed["source_references"] == ["SYN-TABLE-2026"]
    rows = {(row["label"], row["period"]): row for row in parsed["rows"]}
    assert rows[("Revenue", "FY2025")]["value"] == 900
    assert rows[("Revenue", "FY2026")]["value"] == 950
    assert rows[("Dividend per share", "FY2026")]["value"] is None
    assert rows[("Dividend per share", "FY2026")]["status"] == "missing"
    assert any("Dividend per share" in item for item in parsed["missing_information"])
    schema = to_extraction_schema(parsed)
    assert (
        validate_profile_json_text(
            FINANCE_PROFILE, json.dumps(schema), schema_name="financial_extraction"
        )
        == []
    )


def test_csv_table_with_quoted_commas_parentheses_and_unit() -> None:
    text = """Page 1
Source: [SYN-CSV-2026]
Metric,FY2025,FY2026
Revenue (USD million),"1,200",1300
Operating income,(120),not reported
"""
    tables = extract_tables(text)
    assert len(tables) == 1
    assert tables[0]["format"] == "csv"
    parsed = parse_financial_tables(text)
    rows = {(row["label"], row["period"]): row for row in parsed["rows"]}
    assert rows[("Revenue (USD million)", "FY2025")]["value"] == 1200
    assert rows[("Revenue (USD million)", "FY2025")]["unit"] == "USD million"
    assert rows[("Operating income", "FY2025")]["value"] == -120
    assert rows[("Operating income", "FY2026")]["status"] == "missing"


def test_whitespace_aligned_table_with_month_headers() -> None:
    text = """Source: [SYN-BANK-2026]
Account                 Jan 2026    Feb 2026
Opening balance (USD)   5,000       5,500
Deposits                1,200       900
Closing balance (USD)   5,500       6,400
"""
    parsed = parse_financial_tables(text)
    rows = {(row["label"], row["period"]): row for row in parsed["rows"]}
    assert rows[("Opening balance (USD)", "Jan 2026")]["value"] == 5000
    assert rows[("Closing balance (USD)", "Feb 2026")]["period"] == "Feb 2026"
    assert rows[("Closing balance (USD)", "Feb 2026")]["unit"] == "USD"


def test_multi_page_tables_preserve_distinct_page_sources() -> None:
    text = """Page 1
Source: [SYN-MP-TABLE p.1]
| Metric | FY2025 | FY2026 |
| Revenue | 400 | 450 |
Page 2
Source: [SYN-MP-TABLE p.2]
| Metric | FY2025 | FY2026 |
| Operating income | 80 | 90 |
"""
    parsed = parse_financial_tables(text)
    assert len(parsed["tables"]) == 2
    assert "SYN-MP-TABLE p.1" in parsed["source_references"]
    assert "SYN-MP-TABLE p.2" in parsed["source_references"]
    rows = {(row["label"], row["period"]): row for row in parsed["rows"]}
    assert rows[("Revenue", "FY2026")]["source"] == "SYN-MP-TABLE p.1"
    assert rows[("Operating income", "FY2026")]["source"] == "SYN-MP-TABLE p.2"


def test_contradictory_duplicate_rows_are_marked_ambiguous() -> None:
    text = """Source: [SYN-A]
| Metric | FY2026 |
| Revenue | 100 |
Source: [SYN-B]
| Metric | FY2026 |
| Revenue | 120 |
"""
    parsed = parse_financial_tables(text)
    assert all(row["status"] == "ambiguous" for row in parsed["rows"])
    assert any("contradictory" in note.lower() for note in parsed["notes"])


def test_table_parse_endpoint_is_authenticated_shape_and_validates_input() -> None:
    client = TestClient(app)
    response = client.post(
        "/v1/finance/tables/parse",
        json={
            "text": "Source: [SYN-API]\n| Metric | FY2026 |\n| Revenue | 950 |\n",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "financial_table_extraction"
    assert body["deterministic"] is True
    assert body["extraction"]["rows"][0]["label"] == "Revenue"
    assert body["extraction"]["rows"][0]["value"] == 950
    assert (
        validate_profile_json_text(
            FINANCE_PROFILE, json.dumps(body["extraction"]), schema_name="financial_extraction"
        )
        == []
    )

    invalid = client.post("/v1/finance/tables/parse", json={"text": "  "})
    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "VALIDATION_ERROR"
