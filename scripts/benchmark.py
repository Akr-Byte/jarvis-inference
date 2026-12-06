#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible Jarvis inference endpoint.

Environment variables:
  INFERENCE_BASE_URL       Base URL including /v1 (default: http://127.0.0.1:8080/v1)
  INFERENCE_API_KEY        Optional bearer token
  MODEL                    Served model alias (defaults to LLAMACPP_ALIAS)
  PROMPT_CHARS             Approximate input size in characters (default: 512)
  MAX_TOKENS               Requested output tokens (default: 128)
  REQUESTS                 Number of measured samples (default: 3)
  WARMUP_REQUESTS         Unmeasured warm-up requests (default: 0)
  CONCURRENCY              Concurrent clients (default: 1)
  SOCKET_TIMEOUT_SECONDS    Socket read timeout (default: 1800)
  OUTPUT_JSON              Optional path to write the complete JSON report
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BASE_URL = os.getenv("INFERENCE_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")
API_KEY = os.getenv("INFERENCE_API_KEY", "")
MODEL = os.getenv("MODEL", os.getenv("LLAMACPP_ALIAS", "qwen3.5-9b"))
PROMPT_CHARS = max(1, int(os.getenv("PROMPT_CHARS", "512")))
MAX_TOKENS = max(1, int(os.getenv("MAX_TOKENS", "128")))
REQUESTS = max(1, int(os.getenv("REQUESTS", "3")))
WARMUP_REQUESTS = max(0, int(os.getenv("WARMUP_REQUESTS", "0")))
CONCURRENCY = max(1, int(os.getenv("CONCURRENCY", "1")))
SOCKET_TIMEOUT = max(1, int(os.getenv("SOCKET_TIMEOUT_SECONDS", "1800")))
OUTPUT_JSON = os.getenv("OUTPUT_JSON", "")

# Repeated neutral text makes prompt size reproducible without requiring a
# tokenizer dependency. Actual prompt_tokens are taken from backend usage.
_PROMPT_UNIT = (
    "A software engineering service receives a request, validates its inputs, "
    "checks resource limits, performs inference, and returns a structured result. "
)
PROMPT = (_PROMPT_UNIT * ((PROMPT_CHARS // len(_PROMPT_UNIT)) + 1))[:PROMPT_CHARS]


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    # Nearest-rank percentile, stable for small benchmark sample sizes.
    index = max(0, min(len(ordered) - 1, int((fraction * len(ordered)) + 0.999999) - 1))
    return round(ordered[index], 3)


def summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p50": None, "p95": None, "max": None, "mean": None}
    return {
        "min": round(min(values), 3),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": round(max(values), 3),
        "mean": round(statistics.fmean(values), 3),
    }


def host_snapshot() -> dict[str, Any]:
    """Best-effort host telemetry; benchmark still works without psutil/sensors."""
    snapshot: dict[str, Any] = {}
    try:
        import psutil

        snapshot["logical_cpus"] = psutil.cpu_count(logical=True)
        snapshot["physical_cpus"] = psutil.cpu_count(logical=False)
        memory = psutil.virtual_memory()
        snapshot["ram_available_gib"] = round(memory.available / (1024**3), 2)
        frequencies = psutil.cpu_freq()
        if frequencies:
            snapshot["cpu_frequency_mhz"] = {
                "current": round(frequencies.current, 1),
                "min": round(frequencies.min, 1),
                "max": round(frequencies.max, 1),
            }
        temperatures = psutil.sensors_temperatures()
        if temperatures:
            snapshot["temperatures_c"] = {
                name: [
                    {"label": getattr(item, "label", ""), "current": item.current}
                    for item in entries
                    if item.current is not None
                ]
                for name, entries in temperatures.items()
            }
    except Exception:  # Host telemetry must never prevent a benchmark run.
        pass
    return snapshot


def run_one(index: int) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MAX_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    request = urllib.request.Request(f"{BASE_URL}/chat/completions", data=payload, headers=headers)
    started = time.perf_counter()
    first_token_at: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    chunks = 0

    try:
        with urllib.request.urlopen(request, timeout=SOCKET_TIMEOUT) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if any(
                        delta.get(key) for key in ("content", "reasoning_content", "tool_calls")
                    ):
                        chunks += 1
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                usage = event.get("usage")
                if usage:
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
        finished = time.perf_counter()
        total = finished - started
        ttft = (first_token_at - started) if first_token_at is not None else None
        decode_window = max(0.001, total - ttft) if ttft is not None else None
        return {
            "sample": index,
            "ok": True,
            "http_status": response.status,
            "total_seconds": round(total, 3),
            "ttft_seconds": round(ttft, 3) if ttft is not None else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_per_second_to_first_token": (
                round(prompt_tokens / ttft, 3)
                if prompt_tokens is not None and ttft and ttft > 0
                else None
            ),
            "decode_tokens_per_second": (
                round(max(0, completion_tokens - 1) / decode_window, 3)
                if completion_tokens is not None and decode_window
                else None
            ),
            "stream_chunks": chunks,
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "sample": index,
            "ok": False,
            "total_seconds": round(time.perf_counter() - started, 3),
            "error": str(exc),
        }


def main() -> int:
    before = host_snapshot()
    warmup_samples = [run_one(-(i + 1)) for i in range(WARMUP_REQUESTS)]
    wall_started = time.perf_counter()
    if CONCURRENCY == 1:
        samples = [run_one(i + 1) for i in range(REQUESTS)]
    else:
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            samples = list(pool.map(run_one, range(1, REQUESTS + 1)))
    wall_seconds = time.perf_counter() - wall_started
    after = host_snapshot()

    successful = [sample for sample in samples if sample["ok"]]

    def values(key: str) -> list[float]:
        return [float(sample[key]) for sample in successful if sample.get(key) is not None]

    total_tokens = sum(int(sample.get("completion_tokens") or 0) for sample in successful)
    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "endpoint": BASE_URL,
        "model": MODEL,
        "workload": {
            "prompt_chars": PROMPT_CHARS,
            "max_output_tokens": MAX_TOKENS,
            "requests": REQUESTS,
            "warmup_requests": WARMUP_REQUESTS,
            "concurrency": CONCURRENCY,
            "socket_timeout_seconds": SOCKET_TIMEOUT,
        },
        "summary": {
            "successful_requests": len(successful),
            "failed_requests": len(samples) - len(successful),
            "wall_seconds": round(wall_seconds, 3),
            "total_latency_seconds": summarize(values("total_seconds")),
            "ttft_seconds": summarize(values("ttft_seconds")),
            "prompt_tokens_per_second_to_first_token": summarize(
                values("prompt_tokens_per_second_to_first_token")
            ),
            "decode_tokens_per_second": summarize(values("decode_tokens_per_second")),
            "aggregate_output_tokens_per_second": round(total_tokens / max(wall_seconds, 0.001), 3),
        },
        "host_before": before,
        "host_after": after,
        "warmup_samples": warmup_samples,
        "samples": samples,
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if OUTPUT_JSON:
        Path(OUTPUT_JSON).write_text(rendered + "\n", encoding="utf-8")
    return 0 if len(successful) == len(samples) else 1


if __name__ == "__main__":
    sys.exit(main())
