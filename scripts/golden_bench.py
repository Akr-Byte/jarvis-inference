#!/usr/bin/env python3
"""Golden-set benchmark: correctness checks + speed per case, any model.

Runs a fixed case set (short chat, JSON extraction, tool call, long-context
needle recall, Bengali rewrite) against a gateway endpoint and reports
pass/fail plus TTFT / decode tok/s / total time per case. Use it to A/B
models, quantizations, sampling profiles, threads, and speculative decoding
before promoting a change.

Environment:
  INFERENCE_BASE_URL  Base URL including /v1 (default: http://127.0.0.1:8080/v1)
  INFERENCE_API_KEY   Bearer token (default: empty)
  MODEL               Model id to bench (default: automation)
  OUTPUT_JSON         Optional path to write the complete JSON report
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from typing import Any

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from scripts.benchmark import summarize  # noqa: E402

BASE_URL = os.getenv("INFERENCE_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")
API_KEY = os.getenv("INFERENCE_API_KEY", "")
MODEL = os.getenv("MODEL", "automation")
OUTPUT_JSON = os.getenv("OUTPUT_JSON", "")


def _post_stream(payload: dict[str, Any]) -> tuple[float, float, str, dict[str, Any]]:
    """Stream a chat completion; return (ttft_s, total_s, text, usage)."""
    body = json.dumps(
        {**payload, "stream": True, "stream_options": {"include_usage": True}}
    ).encode()
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}),
        },
        method="POST",
    )
    started = time.monotonic()
    ttft: float | None = None
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    tool_slots: dict[int, dict[str, str]] = {}
    with urllib.request.urlopen(req, timeout=1800) as resp:  # noqa: S310 (own gateway)
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if ttft is None:
                ttft = time.monotonic() - started
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    text_parts.append(str(delta["content"]))
                for tc in delta.get("tool_calls") or []:
                    slot = tool_slots.setdefault(
                        int(tc.get("index") or 0), {"name": "", "arguments": ""}
                    )
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])
    total = time.monotonic() - started
    text = "".join(text_parts)
    if tool_slots:
        text += json.dumps(
            {
                "tool_calls": [
                    {"name": s["name"], "arguments": s["arguments"]}
                    for _, s in sorted(tool_slots.items())
                ]
            }
        )
    return (ttft or total), total, text, usage


NEEDLE = "The launch code is turbine-7734."
LONG_CONTEXT = (
    ("Background report paragraph about rivers and trade. " * 600)
    + NEEDLE
    + (" More background follows here. " * 600)
)


def _cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "short_chat",
            "payload": {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
                "max_tokens": 32,
                "temperature": 0,
            },
            "check": lambda t: t.strip().lower().startswith("ok"),
        },
        {
            "name": "json_extraction",
            "payload": {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Extract JSON from this text: "
                            "'Invoice INV-42 total 1200 USD due Friday.' "
                            'Reply with only {"id": ..., "total": ...}.'
                        ),
                    }
                ],
                "max_tokens": 128,
                "temperature": 0,
            },
            "check": lambda t: "INV-42" in t and "1200" in t,
        },
        {
            "name": "tool_call",
            "payload": {
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Read the file /tmp/x.txt using the tool."}
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "description": "Read a text file",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 128,
                "temperature": 0,
            },
            "check": lambda t: "read_file" in t and "/tmp/x.txt" in t,
        },
        {
            "name": "long_context_needle",
            "payload": {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": f"{LONG_CONTEXT}\nQuestion: What is the launch code?",
                    }
                ],
                "max_tokens": 64,
                "temperature": 0,
            },
            "check": lambda t: "turbine-7734" in t,
        },
        {
            "name": "bengali_rewrite",
            "payload": {
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Rewrite this headline in your own Bengali words: "
                            "ঢাকায় ভারী বৃষ্টিতে জলাবদ্ধতা, যানজটে ভোগান্তি"
                        ),
                    }
                ],
                "max_tokens": 256,
            },
            "check": lambda t: len(t.strip()) >= 10 and any("\u0980" <= ch <= "\u09ff" for ch in t),
        },
    ]


def main() -> int:
    only = {name.strip() for name in os.getenv("GOLDEN_ONLY", "").split(",") if name.strip()}
    cases = [c for c in _cases() if not only or c["name"] in only]
    results: list[dict[str, Any]] = []
    for case in cases:
        try:
            ttft, total, text, usage = _post_stream(case["payload"])
            passed = bool(case["check"](text))
            completion = int(usage.get("completion_tokens") or 0)
            gen_seconds = max(total - ttft, 0.001)
            results.append(
                {
                    "case": case["name"],
                    "passed": passed,
                    "ttft_seconds": round(ttft, 2),
                    "total_seconds": round(total, 2),
                    "completion_tokens": completion,
                    "tokens_per_second": round(completion / gen_seconds, 2) if completion else None,
                    "prompt_tokens": usage.get("prompt_tokens"),
                }
            )
            print(
                f"{case['name']:<22} {'PASS' if passed else 'FAIL'} "
                f"ttft={ttft:.1f}s total={total:.1f}s "
                f"tok/s={results[-1]['tokens_per_second']}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - bench records, never dies mid-run
            results.append({"case": case["name"], "passed": False, "error": str(exc)})
            print(f"{case['name']:<22} ERROR {exc}", flush=True)

    passed = sum(1 for r in results if r.get("passed"))
    timed = [r for r in results if "total_seconds" in r]
    report = {
        "model": MODEL,
        "base_url": BASE_URL,
        "passed": passed,
        "total": len(results),
        "total_seconds_summary": summarize([r["total_seconds"] for r in timed]),
        "tok_s_summary": summarize(
            [r["tokens_per_second"] for r in timed if r.get("tokens_per_second")]
        ),
        "cases": results,
    }
    print(json.dumps(report, indent=2))
    if OUTPUT_JSON:
        with open(OUTPUT_JSON, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
