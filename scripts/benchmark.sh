#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -f "$ROOT/.env" ]]; then
  # Read KEY=VALUE without sourcing: engine args may contain unquoted spaces,
  # and a .env file must never be executed as shell code.
  while IFS='=' read -r key value; do
    if [[ -z "$key" || "$key" == \#* ]]; then
      continue
    fi
    key="${key//[[:space:]]/}"
    if [[ -z "$key" || -n "${!key+x}" ]]; then
      continue
    fi
    printf -v "$key" '%s' "$value"
  done < "$ROOT/.env"
fi

BASE_URL="${INFERENCE_BASE_URL:-http://127.0.0.1:8080/v1}"
KEY="${INFERENCE_API_KEY:-}"
REQUESTS="${REQUESTS:-5}"
# Set CONCURRENCY>1 to measure queued/pipelined throughput and p95 TTFT in
# addition to the single-stream summary. Compare before/after engine tuning.
CONCURRENCY="${CONCURRENCY:-1}"
MODEL="${MODEL:-${LLAMACPP_ALIAS:-${DEFAULT_MODEL:-qwen3.5-9b}}}"
MODEL="${MODEL:-qwen3.5-9b}"

python3 - "$BASE_URL" "$KEY" "$MODEL" "$REQUESTS" "$CONCURRENCY" <<'PY'
import json
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

base, key, model, count, concurrency = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    max(1, int(sys.argv[5])),
)
headers = {"Content-Type": "application/json"}
if key:
    headers["Authorization"] = f"Bearer {key}"
body = json.dumps(
    {
        "model": model,
        "messages": [{"role": "user", "content": "Return exactly: benchmark-ok"}],
        "max_tokens": 16,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
).encode()

def run_one():
    req = urllib.request.Request(base + "/chat/completions", body, headers)
    start = time.perf_counter()
    ttft = None
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=180) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            event = json.loads(data)
            if ttft is None:
                content = event.get("choices", [{}])[0].get("delta", {}).get("content")
                if content:
                    ttft = time.perf_counter() - start
            usage = event.get("usage")
            if usage:
                completion_tokens = int(usage.get("completion_tokens") or 0)
    total = time.perf_counter() - start
    # TTFT already includes generation of the first token, so exclude it from
    # the numerator when measuring post-first-token decode throughput.
    decode_seconds = max(0.001, total - (ttft if ttft is not None else total))
    decoded_after_first = max(0, completion_tokens - 1)
    return {
        "total_s": total,
        "ttft_s": ttft if ttft is not None else total,
        "decode_tokens_per_s": (
            decoded_after_first / decode_seconds if decoded_after_first else 0.0
        ),
        "completion_tokens": completion_tokens,
    }


started = time.perf_counter()
if concurrency == 1:
    results = [run_one() for _ in range(count)]
else:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: run_one(), range(count)))
wall_s = time.perf_counter() - started
totals = [item["total_s"] for item in results]
ttfts = [item["ttft_s"] for item in results]
rates = [item["decode_tokens_per_s"] for item in results]


def summary(values):
    ordered = sorted(values)
    return {
        "min": round(ordered[0], 3),
        "median": round(statistics.median(ordered), 3),
        "max": round(ordered[-1], 3),
    }


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 3)


report = {
    "model": model,
    "requests": count,
    "concurrency": concurrency,
    "total_s": summary(totals),
    "ttft_s": summary(ttfts),
    "decode_tokens_per_s": summary(rates),
}
if concurrency > 1:
    report["wall_s"] = round(wall_s, 3)
    report["ttft_s"]["p95"] = percentile(ttfts, 0.95)
    report["aggregate_output_tokens_per_s"] = round(
        sum(item["completion_tokens"] for item in results) / max(0.001, wall_s), 3
    )
print(json.dumps(report, indent=2))
PY
