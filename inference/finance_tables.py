"""Deterministic parsing of financial tables from untrusted document text.

This is an upstream helper for the FINANCE profile: when a document contains
markdown, CSV/TSV or aligned text tables, callers can extract structured rows
deterministically before asking a model to interpret or summarize them. The
parser never executes content, never fetches URLs and treats every cell as
untrusted data. Values are returned as user-provided facts (or explicit missing
markers), not as independently verified figures.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any

MISSING_MARKERS = {
    "",
    "-",
    "--",
    "—",
    "–",
    "n/a",
    "na",
    "n.m.",
    "nm",
    "not provided",
    "not supplied",
    "not reported",
    "missing",
    "none",
    "null",
}

_LABEL_HEADERS = {
    "metric",
    "label",
    "item",
    "line item",
    "line-item",
    "description",
    "account",
    "category",
    "name",
}
_VALUE_HEADERS = {"value", "amount", "total", "figure", "balance"}
_PERIOD_PATTERN = re.compile(
    r"(?i)^(?:fy\s*)?(?:19|20)\d{2}(?:\s*(?:q[1-4]|h[12]|m[1-12]))?$|"
    r"^(?:q[1-4]|h[12])\s*(?:19|20)?\d{2}$|^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"[a-z]*\s+(?:19|20)\d{2}$"
)
_CURRENCY_CODES = (
    "USD",
    "EUR",
    "GBP",
    "JPY",
    "CHF",
    "CAD",
    "AUD",
    "NZD",
    "CNY",
    "HKD",
    "SGD",
    "INR",
    "BDT",
    "THB",
    "AED",
    "SAR",
    "PKR",
    "MYR",
    "IDR",
    "KRW",
    "SEK",
    "NOK",
    "DKK",
    "TRY",
    "ZAR",
    "BRL",
    "MXN",
)
_CURRENCY_SYMBOLS = "$€£¥₹৳฿₩₺₽"
_SCALE_WORDS = ("thousand", "million", "billion", "trillion", "mn", "bn", "k", "m")
_SOURCE_LINE = re.compile(r"(?i)\b(?:source|filing|document)\s*:\s*(.+)")
_SOURCE_BRACKET = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9._/\- ]{1,80})\]")
_SEPARATOR_CELL = re.compile(r"^\s*:?-{2,}:?\s*$")
_MISSING_PHRASES = (
    "not provided",
    "not supplied",
    "not reported",
    "n/a",
    "missing",
    "none",
    "null",
)


def _cell(value: Any) -> str:
    return str(value if value is not None else "").strip()


def _split_markdown_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith(r"\|"):
        text = text[:-1]
    # Split on unescaped pipes.
    parts = re.split(r"(?<!\\)\|", text)
    return [part.replace(r"\|", "|").strip() for part in parts]


def _is_markdown_separator(line: str) -> bool:
    if "-" not in line or "|" not in line:
        return False
    cells = _split_markdown_row(line)
    return len(cells) >= 2 and all(_SEPARATOR_CELL.match(cell) for cell in cells)


def _source_for_line(lines: list[str], index: int, default_source: str | None) -> str:
    for back in range(index - 1, max(-1, index - 8), -1):
        candidate = lines[back].strip()
        if not candidate:
            continue
        if candidate.startswith("|"):
            continue
        match = _SOURCE_LINE.search(candidate)
        if match:
            bracket = _SOURCE_BRACKET.search(match.group(1))
            return (bracket.group(1) if bracket else match.group(1)).strip()
        bracket = _SOURCE_BRACKET.search(candidate)
        if bracket:
            return bracket.group(1).strip()
    return default_source or "not provided"


def _extract_markdown_tables(lines: list[str], default_source: str | None) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    index = 0
    while index < len(lines) - 1:
        header_line = lines[index]
        if "|" not in header_line:
            index += 1
            continue
        headers = _split_markdown_row(header_line)
        if len(headers) < 2:
            index += 1
            continue
        next_line = lines[index + 1]
        has_separator = _is_markdown_separator(next_line)
        if has_separator:
            separator = _split_markdown_row(next_line)
            if len(separator) != len(headers):
                index += 1
                continue
            cursor = index + 2
        elif "|" in next_line:
            # Many OCR/extracted statements omit the markdown separator row.
            cursor = index + 1
        else:
            index += 1
            continue
        rows: list[list[str]] = []
        while cursor < len(lines) and "|" in lines[cursor]:
            cells = _split_markdown_row(lines[cursor])
            if not any(cell.strip() for cell in cells):
                break
            if len(cells) < len(headers):
                cells = [*cells, *([""] * (len(headers) - len(cells)))]
            elif len(cells) > len(headers):
                cells = cells[: len(headers)]
            rows.append(cells)
            cursor += 1
        if rows:
            tables.append(
                {
                    "format": "markdown",
                    "source": _source_for_line(lines, index, default_source),
                    "headers": headers,
                    "rows": rows,
                }
            )
            index = cursor
        else:
            index += 1
    return tables


def _delimited_columns(line: str, delimiter: str) -> int:
    if delimiter == "\t":
        return len(line.split("\t"))
    try:
        return len(next(csv.reader([line])))
    except (csv.Error, StopIteration):
        return 0


def _looks_like_delimited_block(lines: list[str], delimiter: str) -> bool:
    if len(lines) < 2:
        return False
    counts = [_delimited_columns(line, delimiter) for line in lines]
    if counts[0] < 2 or any(count != counts[0] for count in counts):
        return False
    # Avoid treating ordinary prose with commas as a table.
    return bool(any(char.isdigit() for char in "".join(lines[:2])) or delimiter == "\t")


def _extract_delimited_tables(lines: list[str], default_source: str | None) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        matched = False
        line = lines[index]
        if line.strip() and "|" not in line:
            for delimiter, fmt in (("\t", "tsv"), (",", "csv")):
                if delimiter not in line:
                    continue
                expected = _delimited_columns(line, delimiter)
                if expected < 2:
                    continue
                block = [line]
                cursor = index + 1
                while (
                    cursor < len(lines)
                    and lines[cursor].strip()
                    and "|" not in lines[cursor]
                    and _delimited_columns(lines[cursor], delimiter) == expected
                ):
                    block.append(lines[cursor])
                    cursor += 1
                if not _looks_like_delimited_block(block, delimiter):
                    continue
                if delimiter == "\t":
                    parsed = [row.split("\t") for row in block]
                else:
                    parsed = list(csv.reader(io.StringIO("\n".join(block))))
                parsed = [
                    [_cell(cell) for cell in row] for row in parsed if any(_cell(c) for c in row)
                ]
                if len(parsed) >= 2 and len(parsed[0]) >= 2:
                    header = parsed[0]
                    rows = []
                    for row in parsed[1:]:
                        if len(row) < len(header):
                            row = [*row, *([""] * (len(header) - len(row)))]
                        rows.append(row[: len(header)])
                    tables.append(
                        {
                            "format": fmt,
                            "source": _source_for_line(lines, index, default_source),
                            "headers": header,
                            "rows": rows,
                        }
                    )
                    index = cursor
                    matched = True
                    break
        if not matched:
            index += 1
    return tables


def _extract_whitespace_tables(
    lines: list[str], default_source: str | None
) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    index = 0
    while index < len(lines) - 1:
        first = lines[index].rstrip()
        if not first.strip() or "|" in first or "\t" in first:
            index += 1
            continue
        header_cells = re.split(r"\s{2,}", first.strip())
        if len(header_cells) < 2:
            index += 1
            continue
        rows: list[list[str]] = []
        cursor = index + 1
        while cursor < len(lines):
            line = lines[cursor].rstrip()
            if not line.strip() or "|" in line or "\t" in line:
                break
            cells = re.split(r"\s{2,}", line.strip())
            if len(cells) < 2:
                break
            if len(cells) < len(header_cells):
                cells = [*cells, *([""] * (len(header_cells) - len(cells)))]
            rows.append(cells[: len(header_cells)])
            cursor += 1
        if rows:
            tables.append(
                {
                    "format": "whitespace",
                    "source": _source_for_line(lines, index, default_source),
                    "headers": header_cells,
                    "rows": rows,
                }
            )
            index = cursor
        else:
            index += 1
    return tables


def extract_tables(text: str, *, default_source: str | None = None) -> list[dict[str, Any]]:
    """Extract markdown/CSV/TSV/aligned tables from untrusted text."""
    if not isinstance(text, str) or not text.strip():
        return []
    lines = text.splitlines()
    tables: list[dict[str, Any]] = []
    tables.extend(_extract_markdown_tables(lines, default_source))
    # Delimited/whitespace extraction ignores pipe lines internally.
    tables.extend(_extract_delimited_tables(lines, default_source))
    tables.extend(_extract_whitespace_tables(lines, default_source))
    # De-duplicate identical tables while preserving order.
    seen: set[tuple] = set()
    unique: list[dict[str, Any]] = []
    for table in tables:
        key = (
            table["format"],
            tuple(table["headers"]),
            tuple(tuple(row) for row in table["rows"]),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(table)
    return unique


def _parse_cell_value(raw: str, header: str = "") -> tuple[Any, str, bool]:
    """Return (value, unit, is_missing) for a raw table cell."""
    text = _cell(raw)
    lowered = text.lower().strip()
    if any(marker == lowered for marker in MISSING_MARKERS) or any(
        phrase == lowered for phrase in _MISSING_PHRASES
    ):
        return None, "", True

    unit = ""
    header_unit = re.search(
        r"(?i)\b(?:in\s+)?(" + "|".join(_CURRENCY_CODES) + r")\s*"
        r"(thousand|million|billion|trillion|k|m|bn|mn)?\b",
        header,
    )
    if header_unit:
        unit = f"{header_unit.group(1).upper()} {header_unit.group(2) or ''}".strip()
    percent = text.endswith("%")
    negative = text.startswith("(") and text.endswith(")")
    cleaned = text.replace(",", "").strip()
    for code in _CURRENCY_CODES:
        if re.search(rf"(?i)\b{code}\b", cleaned):
            scale_match = re.search(
                r"(?i)\b(thousand|million|billion|trillion|k|m|bn|mn)\b", cleaned
            )
            unit = f"{code.upper()} {scale_match.group(1).lower() if scale_match else ''}".strip()
            cleaned = re.sub(rf"(?i)\b{code}\b", "", cleaned)
            break
    for symbol in _CURRENCY_SYMBOLS:
        if symbol in cleaned:
            if not unit:
                unit = symbol
            cleaned = cleaned.replace(symbol, "")
    scale = ""
    for word in _SCALE_WORDS:
        if re.search(rf"(?i)\b{re.escape(word)}\b", cleaned):
            scale = word.lower()
            cleaned = re.sub(rf"(?i)\b{re.escape(word)}\b", "", cleaned)
            if not unit:
                unit = scale
            elif scale and scale not in unit:
                unit = f"{unit} {scale}".strip()
            break
    cleaned = cleaned.replace("%", "").strip()
    if negative:
        cleaned = cleaned.strip("()")
        cleaned = f"-{cleaned}"
    try:
        if cleaned and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned):
            number: int | float = float(cleaned)
            if number.is_integer():
                number = int(number)
            if percent:
                unit = "%"
            return number, unit, False
    except ValueError:
        pass
    if percent:
        unit = "%"
    return text, unit, False


def _normalize_header(value: str) -> str:
    return _cell(value).lower().replace("_", " ").strip()


def _is_period_header(header: str) -> bool:
    if _PERIOD_PATTERN.match(header.strip()):
        return True
    normalized = _normalize_header(header)
    return (
        normalized not in _LABEL_HEADERS
        and normalized not in _VALUE_HEADERS
        and bool(re.search(r"(?i)\b(19|20)\d{2}\b|\bq[1-4]\b|\bh[12]\b", header))
    )


def financial_rows_from_tables(
    tables: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Convert extracted tables into extraction-schema row records."""
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    notes: list[str] = []
    for table_index, table in enumerate(tables):
        headers = [str(item) for item in table.get("headers") or []]
        if len(headers) < 2:
            notes.append(f"table {table_index + 1} skipped: fewer than two columns")
            continue
        label_index = next(
            (i for i, header in enumerate(headers) if _normalize_header(header) in _LABEL_HEADERS),
            0,
        )
        value_columns = [i for i in range(len(headers)) if i != label_index]
        if not value_columns:
            continue
        period_headers = [i for i in value_columns if _is_period_header(headers[i])]
        if period_headers:
            data_columns = period_headers
        else:
            data_columns = [
                i for i in value_columns if _normalize_header(headers[i]) in _VALUE_HEADERS
            ]
            if not data_columns:
                data_columns = [value_columns[-1]]
        source = _cell(table.get("source")) or "not provided"
        if source == "not provided":
            missing.append(f"table {table_index + 1} source not provided")
        for raw_row in table.get("rows") or []:
            row = list(raw_row)
            if label_index >= len(row):
                continue
            label = _cell(row[label_index])
            if not label:
                continue
            for column_index in data_columns:
                raw_value = row[column_index] if column_index < len(row) else ""
                header = headers[column_index] if column_index < len(headers) else ""
                value, unit, is_missing = _parse_cell_value(raw_value, header)
                if not unit:
                    # Try label/header suffix units like "Revenue (USD million)".
                    unit_match = re.search(
                        r"(?i)\(?\b(" + "|".join(_CURRENCY_CODES) + r")\s*"
                        r"(thousand|million|billion|trillion|k|m|bn|mn)?\)?",
                        f"{header} {label}",
                    )
                    if unit_match:
                        unit = f"{unit_match.group(1).upper()} {unit_match.group(2) or ''}".strip()
                period = headers[column_index].strip() if period_headers else "not specified"
                if (
                    not period_headers
                    and _normalize_header(headers[column_index]) not in _VALUE_HEADERS
                ):
                    period = headers[column_index].strip() or "not specified"
                if is_missing:
                    missing.append(f"{label} ({period}) not provided in source")
                rows.append(
                    {
                        "label": label,
                        "value": value,
                        "unit": unit,
                        "period": period,
                        "source": source,
                        "status": "missing" if is_missing else "user_provided",
                    }
                )
    # Detect contradictory duplicate label/period rows deterministically.
    seen: dict[tuple[str, str], list[Any]] = {}
    for row in rows:
        key = (str(row["label"]).lower(), str(row["period"]).lower())
        seen.setdefault(key, []).append(row["value"])
    for (label, period), values in seen.items():
        non_null = {json_like(v) for v in values if v is not None}
        if len(non_null) > 1:
            notes.append(f"contradictory values for {label} ({period}): {sorted(non_null)}")
            for row in rows:
                if str(row["label"]).lower() == label and str(row["period"]).lower() == period:
                    row["status"] = "ambiguous"
    return rows, missing, notes


def json_like(value: Any) -> str:
    if isinstance(value, (int, float)):
        return str(value)
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def parse_financial_tables(text: str, *, default_source: str | None = None) -> dict[str, Any]:
    """Return a deterministic extraction-schema-shaped result for supplied text."""
    tables = extract_tables(text, default_source=default_source)
    rows, missing, notes = financial_rows_from_tables(tables)
    sources = sorted(
        {
            str(table.get("source"))
            for table in tables
            if table.get("source") and table.get("source") != "not provided"
        }
    )
    return {
        "source_references": sources,
        "rows": rows,
        "missing_information": list(dict.fromkeys(missing)),
        "notes": list(dict.fromkeys(notes)),
        "tables": tables,
    }


def to_extraction_schema(result: dict[str, Any]) -> dict[str, Any]:
    """Strip parser-internal fields for the profile extraction JSON schema."""
    return {
        "source_references": list(result.get("source_references") or []),
        "rows": list(result.get("rows") or []),
        "missing_information": list(result.get("missing_information") or []),
        "notes": list(result.get("notes") or []),
    }
