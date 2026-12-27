# Load Testing and Resource Sizing

This document records how to load-test Jarvis Inference and the minimum
resources needed for balanced performance per deployment profile. "Balanced"
here means: the service stays within its memory/CPU ceiling, the gateway queue
does not grow unbounded, and end-to-end latency is acceptable for the intended
workload (not maximum throughput).

## Profiles and service ceilings

Source of truth: `docker-compose.yml` (full) and
`docker-compose.lightweight.yml` (lightweight). Limits are container ceilings.

| Service | Full profile | Lightweight profile | Notes |
|---|---:|---:|---|
| Gateway (`jarvis-inference`) | 0.4 CPU / 1 GiB, conc 4, queue 64 | 0.4 CPU / 512 MiB, conc 1, queue 16 | Admission control; not the inference bottleneck. |
| Small chat (`llama-small-server`, gemma3-4b Q4_K_M) | 8 CPU / 16 GiB, ctx 131072, parallel 2, threads 8 | 1.25 CPU / 5.5 GiB, ctx 32768, parallel 1, threads 2 | Main automation/chat engine. |
| Embeddings (`llama-embed-server`, nomic v1.5 Q8) | 2 CPU / 4 GiB | 0.20 CPU / 768 MiB | Separate from chat. |
| MoE coding (`llama-moe-server`, profile `moe`) | 12 CPU / 48 GiB, ctx 65536x4 (KV unified) | n/a | On-demand; stop when idle to free RAM. |
| SDXL (`sd-server`, profile `image-generation`) | 6 CPU / 10 GiB | 2 CPU / 6 GiB, exclusive mode on 8 GiB hosts | Serialize image jobs. |
| OCR (`ocr-server`) | 0.1 CPU / 384 MiB | 0.1 CPU / 384 MiB | Tesseract, model-free. |
| TTS (`tts-server`, profile `audio`) | 4 CPU / 4 GiB | n/a | Optional. |
| Whisper (`whisper-server`, profile `audio`) | 6 CPU / 8 GiB | n/a | Optional. |
| Wan video (`wan-server`, profile `video`) | 12 CPU / 32 GiB | n/a | Experimental on CPU; GPU recommended. |

## Observed baseline (full stack, this host, smoke sample)

Measured 2026-12-26 against a running full stack (gateway auth enabled). Small
chat was already under live load; it was not benchmarked here.

| Service / test | Result | Observed footprint |
|---|---|---:|
| Embeddings, `nomic-embed-text`, 20 req, concurrency 4, gateway `/v1/embeddings` | 20/20 ok, latency min/p50/p95/max = 0.03/0.19/0.23/0.26 s, 21.6 rps, 768 dims | 194 MiB idle |
| Chat, `mellum-2.1-thinking` (MoE), 1 warm + 2 measured, 256-char prompt, 64 max tokens, c=1 | 2/2 ok, TTFT 0.17-0.18 s (warm), total 2.76-3.29 s, decode 20-24 tok/s, prefill ~332-349 tok/s | 13.8 GiB resident / 48 GiB limit |
| OCR, Tesseract, small PNG | ok, 0.85 s, correct text | 56-76 MiB |
| Small chat `gemma3-4b` (full, 131k ctx, parallel 2) | not benchmarked (busy); see command below | 11.6 GiB / 16 GiB limit while active |
| SDXL / Whisper / TTS / Wan | not benchmarked (expensive/contended) | SD 58 MiB idle, TTS 46 MiB, Whisper 45 MiB, Wan 35 MiB |

These numbers are host-dependent (CPU model, thermal state, other load). Re-run
on the target host before sizing.

## Newsroom traffic benchmark (realistic automation payload)

Newsroom rewrite/prepublish requests are larger than the 256-char smoke test:
they include article/context prompt text and expect a structured completion.
Use them as the sizing benchmark for the `automation`/small-chat path.

Reported field result (lightweight profile, 2 vCPU / 8 GiB RAM, 1 parallel
request, gemma3-4b Q4_K_M, 32k ctx, threads=2, batch 256/ubatch 128):
- 1 newsroom request did not complete within 20 minutes.

This is consistent with CPU-only small-model limits: prefill/decode on 2 threads
is slow, and large prompts amplify prefill time. Treat 2 vCPU/8 GiB as
functional for small prompts/embeddings/OCR, but undersized for newsroom-sized
chat payloads at interactive latency.

Recommended minimums for newsroom-sized requests (gemma3-4b Q4_K_M, 1 slot):

| Target | CPU | RAM | Context | Expected behavior |
|---|---:|---:|---:|---|
| Not recommended | 2 vCPU | 8 GiB | 32k | Large newsroom request can exceed 20 min / stall for practical use. |
| Minimum viable (async only) | 4 vCPU | 8-12 GiB | 8k-16k | May complete, but still slow; keep queue=1, no concurrency. |
| Balanced | 8 vCPU | 12-16 GiB | 16k-32k | Usable for serialized automation; measure TTFT and total. |
| Comfortable (full profile) | 8+ CPU | 16 GiB+ for small model; 48 GiB for MoE | per compose | Supports larger context/parallelism; still CPU-bound. |

Also reduce prompt/context where possible (shorter inputs, lower
`MAX_CONTEXT_LENGTH`/`LLAMA_CTX_SIZE` to fit the real workload) before adding
CPU.

## How to run load tests

Chat latency/throughput (existing script, OpenAI-compatible):

```bash
# smoke (small prompt)
INFERENCE_BASE_URL=http://127.0.0.1:8080/v1 INFERENCE_API_KEY=... \
  MODEL=gemma3-4b PROMPT_CHARS=512 MAX_TOKENS=128 \
  REQUESTS=10 WARMUP_REQUESTS=1 CONCURRENCY=1 \
  python3 scripts/benchmark.py

# newsroom-like prompt size (adjust PROMPT_CHARS/MAX_TOKENS to real payload)
INFERENCE_BASE_URL=http://127.0.0.1:8080/v1 INFERENCE_API_KEY=... \
  MODEL=gemma3-4b PROMPT_CHARS=12000 MAX_TOKENS=800 \
  REQUESTS=3 WARMUP_REQUESTS=1 CONCURRENCY=1 SOCKET_TIMEOUT_SECONDS=3600 \
  python3 scripts/benchmark.py

# concurrency sweep (watch latency, queue time, 429/5xx)
for c in 1 2 4; do
  INFERENCE_BASE_URL=http://127.0.0.1:8080/v1 INFERENCE_API_KEY=... \
    MODEL=gemma3-4b PROMPT_CHARS=12000 MAX_TOKENS=800 REQUESTS=5 CONCURRENCY=$c \
    python3 scripts/benchmark.py
done
```

Embeddings saturation (gateway `/v1/embeddings`):

```bash
# use a short Python loop with concurrency 1/4/8; keep batch <= MAX_EMBEDDING_BATCH_SIZE
# record p50/p95 latency, rps, and docker stats memory.
```

Soak/readiness:

```bash
DURATION_SECONDS=600 INTERVAL_SECONDS=10 bash scripts/soak.sh
```

Resource sampling during tests (separate shell):

```bash
docker stats --no-stream --format 'table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}'
```

## What to capture

- Workload: model/alias, prompt chars/tokens, max output tokens, concurrency, requests.
- Latency: TTFT, total, p50/p95/max; decode tok/s and prefill tok/s.
- Errors: 4xx/429/5xx/timeouts, queue rejections.
- Resources: CPU%, RSS/memory ceiling, swap activity, OOM/restarts.
- Host: CPU model/count, RAM, thermal throttling, storage type.

For a pass/fail decision, use the real client payload shape (newsroom traffic)
and a deadline (e.g. "complete within N minutes"). Do not size from the 256-char
smoke test alone.

## Measured minimum resources (2026-12, this host)

Baseline measured against the running full-profile stack (same models/quantization; accuracy unchanged because model+quant unchanged). Benchmark: `scripts/benchmark.py`, 256-char prompt, 64 max tokens, 1 warmup + 3 measured (coding: 1+2), concurrency 1.

| Service / model | Observed RSS (loaded) | Baseline limit (running) | CPU benchmark | Recommended minimum limit (match baseline) |
|---|---:|---:|---|---|
| `llama-small-server` (Qwen3-8B Q4, 16k ctx, 4 slots) | ~13.2 GiB | 8 CPU / 16 GiB | 8 CPU: 19.7 tok/s, TTFT 0.30s (baseline); 6 CPU: 16.3 tok/s, 0.36s; 4 CPU: 12.0 tok/s, 0.33s; 2 CPU: 4.6 tok/s, 1.08s | **8 CPU / 16 GiB** (6 CPU is ~17% slower decode) |
| `llama-moe-server` (Qwen3-Coder-30B-A3B Q4, 128k ctx) | ~13.7 GiB | 12 CPU / 48 GiB | 12 CPU: 33.1 tok/s, TTFT 0.12s (baseline); 10 CPU: 32.5 tok/s, 0.13s; 8 CPU: 31.2 tok/s, 0.13s | **12 CPU / 32 GiB** for baseline; **10 CPU / 32 GiB** near-equivalent (~2% decode delta) |
| `llama-embed-server` (nomic-embed-text-v1.5 Q8) | ~0.19 GiB | 4 CPU / 4 GiB | n/a (embedding latency dominated by model) | **2 CPU / 2 GiB** |
| `sd-server` (SDXL turbo) | ~2.8 GiB | 6 CPU / 10 GiB | n/a (image generation) | **6 CPU / 8 GiB** (raise for larger SD models) |
| `whisper-server` (base.en, idle) | ~0.04 GiB | 6 CPU / 8 GiB | n/a | **4 CPU / 4 GiB** (raise for larger whisper models) |
| `tts-server` (Piper, idle) | ~0.05 GiB | 4 CPU / 4 GiB | n/a | **2 CPU / 2 GiB** |
| `wan-server` (video, idle/on-demand) | ~0.03 GiB idle | 12 CPU / 32 GiB | n/a (on-demand) | **8 CPU / 24 GiB** conservative default; set per actual Wan model |
| `jarvis-inference` (gateway) | ~0.06 GiB | 1 GiB | see in-process load test | **1 CPU / 1 GiB** |

Notes:
- "Match today's performance and accuracy" = same model/quant/config => same accuracy; CPU/memory limits must avoid throttling/OOM.
- Memory minimums must cover model weights + KV cache at configured context/parallel slots; RSS grows with context and concurrent slots.
- Full compose defaults were updated to env-overridable limits with the above headroom (`docker-compose.yml`). Override via `SMALL_CPUS/SMALL_MEMORY`, `MOE_CPUS/MOE_MEMORY`, etc.
- Full `llama-small-server` default context aligned to 32k (`SMALL_CTX_SIZE`, matches provider config / Newsroom rewrite+review workload) instead of 131k, and prompt cache RAM capped to 2GiB (`SMALL_CACHE_RAM_MIB`) to reduce idle/loaded KV+cache footprint.
- Re-run benchmarks on the target host before tightening below these values.
