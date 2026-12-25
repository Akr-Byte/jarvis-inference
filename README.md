# jarvis-inference

**Production-grade local inference gateway for the Jarvis stack.**

[![CI](https://github.com/Akr-Byte/jarvis-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/Akr-Byte/jarvis-inference/actions/workflows/ci.yml)
[![Release](https://github.com/Akr-Byte/jarvis-inference/releases/badge.svg)](https://github.com/Akr-Byte/jarvis-inference/releases)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-beta-blue)](https://github.com/Akr-Byte/jarvis-inference/releases)

The dedicated inference VM owns model execution for the Jarvis stack. This repository is the
OpenAI-compatible HTTP gateway: an agent-facing API that schedules bounded generations against a
local model backend (Ollama, or an optional llama.cpp server) and speaks the OpenAI wire format.

- Agent consumers — the standalone **Jarvis CLI** and the optional **AI Stack** control plane — are
  independent sibling clients of this gateway. Neither runs the model backend itself.
- The gateway owns the model allowlist, bounded queue, concurrency limit, backend timeouts and
  resource limits.
- Jarvis remains usable for local repository work when AI Stack is stopped, and AI Stack remains
  usable when the CLI is not installed.
- Shared library code — environment parsing, credential comparison, redaction, error envelopes and
  request-id validation — comes from `jarvis-agent-core==0.25.0`. The gateway owns model scheduling,
  provider backends and process supervision only.

**Current release: `0.9.0`** — see [CHANGELOG.md](CHANGELOG.md) for release notes.

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Install](#install)
- [Configuration](#configuration)
- [Production and constrained-host profiles](#production-and-constrained-host-profiles)
- [Queueing and CPU-only operation](#queueing-and-cpu-only-operation)
- [Embedding efficiency](#embedding-efficiency)
- [Reasoning models](#reasoning-models)
- [Deployment lifecycle](#deployment-lifecycle)
- [Operations](#operations)
- [Model integrity](#model-integrity)
- [Security](#security)
- [Development](#development)
- [Operational validation](#operational-validation)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Support](#support)
- [License](#license)

## Overview

`jarvis-inference` is a local inference gateway and runtime supervisor. It exposes an
OpenAI-compatible API while keeping model policy, admission and process lifecycle outside the
inference engine:

- `POST /v1/chat/completions` — chat completions with optional streaming (SSE), tool calls and
  reasoning content.
- `POST /v1/embeddings` — embedding generation with batched backend submission.
- `GET /v1/models` — model listing for the configured registry.
- `GET /v1/capabilities` — capability advertisement for clients.
- `GET /v1/inference/status` — in-process inference/runtime status.
- `GET /v1/runtime/status` and `/v1/runtime/capabilities` — authenticated engine process state and
  probed llama.cpp options.
- `GET /v1/model-registry` and `GET /v1/models/{id}` — authenticated discovered, registered,
  available and loaded model metadata.
- `POST /v1/models/{id}/load` and `/unload` — authenticated idle-only managed model lifecycle.
- `GET /health` and `GET /ready` — liveness and readiness probes.
- `GET /metrics` — Prometheus metrics.
- `GET /` (also `/ui`) — live dashboard: running tasks with age, source client, ~tokens and ~tok/s, queue/slot usage, recorded token totals and recent runs (paste the API key once; it stays in the browser).
- Run records carry a `source` attribution classified from the client User-Agent product token (`newsroom`, `ai-stack`, `forge`, `jarvis-cli`, `opencode`, …); `/stats` reports weighted decode/prefill tok/s plus `by_source`/`by_kind` breakdowns (embeddings excluded from generation rates).
- Optional MoE quality route (`nemotron-30b-a3b`, compose profile `moe`, off by default) and per-route `sampling` defaults in `config/providers.yaml` (applied only when the client omits a key). `scripts/golden_bench.py` runs the golden case set (chat/JSON/tool/needle/Bengali) with TTFT + tok/s per case for A/B decisions.

Design goals for the current CPU-only single-user deployment:

1. **Bounded concurrency** — one active generation at a time; a bounded waiting queue prevents
   unbounded work accumulation.
2. **Fail-closed admission** — oversized bodies, oversized prompts and explicit queue rejections are
   rejected before a backend generation starts.
3. **OpenAI wire-format compatibility** — OpenAI-style error envelopes, indexed streaming tool-call
   deltas, final usage chunks and context-limit errors.
4. **Reasoning control** — explicit `think` handling for Qwen3-family models so reasoning tokens do
   not silently consume the completion budget.
5. **Operational safety** — circuit breaker, backend timeouts, graceful shutdown, resource limits and
   Prometheus metrics.

## Architecture

```text
Jarvis CLI (local agent)           AI Stack (optional remote control plane)
          |                                      |
          +------------------+-------------------+
                             |
                             v
                     jarvis-inference
                     OpenAI-compatible API
                       /            \
              Ollama adapter    llama.cpp adapter
                                    |
                         managed or external process
```

The dedicated inference VM owns model execution. Jarvis and AI Stack are independent sibling
consumers of the gateway; neither consumer runs Ollama or LiteLLM. Jarvis local execution must remain
usable when AI Stack is stopped. The gateway owns the model allowlist, bounded queue, concurrency,
backend timeouts and resource limits.

Ollama remains an inference engine with its own model store and lifecycle. llama.cpp supplies the
GGUF runtime and optimized kernels; in native managed mode Jarvis starts and supervises its
`llama-server` process while leaving tensor execution and KV/prompt caching inside llama.cpp.
External llama-server and Ollama workflows remain supported through independent HTTP adapters.

## Deployment profiles

There are two canonical deployment paths, each with one Compose file and one script:

- **Lightweight:** `docker-compose.lightweight.yml` + `./deploy-lightweight.sh`. Small local chat model, dedicated Nomic embeddings and optional exclusive SDXL Turbo image generation for a 2-vCPU / 8-GiB host. Run `./deploy-lightweight.sh --image-generation` to switch from text/embeddings to image generation; run `./deploy-lightweight.sh --text` to switch back.
- **Full:** `docker-compose.yml` + `./deploy-full.sh`. Includes small chat, dedicated embeddings, optional MoE, SDXL Turbo, audio and video profiles. Enable optional capabilities with `--with-moe`, `--with-image-generation`, `--with-audio` and `--with-video`.

Both scripts create `.env` and `config/providers.yaml` from tracked examples when missing, require a real API key, and default `MODEL_DIRECTORY` to `$HOME/models`. The full profile is intended for a larger host; do not assume all optional models can run concurrently.

## Quick start

Requirements: Docker Engine, Docker Compose v2 and `curl`.

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
cp .env.example .env
chmod 600 .env
# llama engines mount MODEL_DIRECTORY read-only at /models (default ~/models in the
# shipped .env). The shipped profile pins Gemma-3-4B-it Q4_K_M at 131072 tokens (its 128K window) on llama-small-server.
mkdir -p ~/models/gemma3-4b
cp /path/to/Gemma-3-4B-Q4_K_M.gguf ~/models/gemma3-4b/
# Set INFERENCE_BIND_ADDRESS=0.0.0.0 and a long INFERENCE_API_KEY for remote access.
./deploy-full.sh
```

The installer validates Docker/Compose, checks that a GGUF model is mounted, builds the bundled
llama-server image and the gateway, starts both services, waits for readiness, and runs
authenticated smoke checks. The llama-server binary is installed inside its image; no host binary
is required. Ollama remains available through `docker-compose.ollama.yml`.

Verify the deployment:

```bash
docker compose ps
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready
curl -sS -H "Authorization: Bearer $INFERENCE_API_KEY" http://127.0.0.1:8080/v1/capabilities
```

## Pod-to-pod consumers

For a personal testing deployment where Forge calls this gateway over a Docker network
instead of `host.docker.internal`, create a shared `jarvis-ai` network and start with
`docker compose -f docker-compose.yml -f docker-compose.forge-network.yml up -d --build`.
Only the authenticated gateway joins the shared network; the unauthenticated
`llama-server` stays on the project network. The end-to-end setup, including the
GitHub webhook bot and required secrets, is documented in
[Forge's personal-use guide](https://github.com/Akr-Byte/Forge/blob/master/docs/personal-use.md).
Keep `INFERENCE_BIND_ADDRESS=127.0.0.1` for this local pod-to-pod path.

## Install

For a dedicated inference VM serving either standalone Jarvis or AI Stack, set before install:

```env
INFERENCE_BIND_ADDRESS=0.0.0.0
INFERENCE_API_KEY=<long-random-secret>
```

Keep TCP 8080 restricted to the private network or trusted clients. Ollama port 11434 is never
published.

Install:

```bash
./deploy-full.sh
```

## Configuration

Runtime settings live in `inference/config.py`. Only the settings explicitly parsed from the
environment there are configurable via env; everything else is a code-controlled default (marked
† in the table: change it in `inference/config.py`, not the environment). The default
`docker-compose.yml` runs llama-small-server (gemma3-4b, automation/default) in its own container
and points the gateway at it with `LLAMACPP_URL=http://llama-small-server:8080`; the larger coding
model (Nemotron-30B-A3B) runs on the profile-gated llama-moe-server. Model files are discovered
under the code-controlled `MODEL_DIRECTORY`; Compose bind-mounts the host `./models` directory
read-only at `/models`. Highlights:

| Setting | Default | Description |
| --- | --- | --- |
| `INFERENCE_HOST` † | `0.0.0.0` | Gateway bind host. |
| `INFERENCE_PORT` † | `8080` | Gateway bind port. |
| `INFERENCE_BIND_ADDRESS` † | `127.0.0.1` | Host-side bind address; set to `0.0.0.0` for remote access. |
| `INFERENCE_API_KEY` | *(empty)* | Bearer token required by authenticated endpoints; required when remotely reachable. |
| `SD_SERVER_API_KEY` | *(empty)* | Shared secret for the optional sd-server illustration engine; must match the Newsroom deployment's `SD_SERVER_API_KEY`. |
| `SD_SERVER_PORT` | `8095` | Host port published for sd-server (compose `${SD_SERVER_PORT:-8095}`). |
| `SD_BIND_HOST` | `0.0.0.0` | Host publish address for sd-server (`${SD_BIND_HOST:-0.0.0.0}`); set `127.0.0.1` for a local-only posture. |
| `TTS_SERVER_API_KEY` | *(empty)* | Shared secret for the optional tts-server speech engine. |
| `WHISPER_SERVER_API_KEY` | *(empty)* | Shared secret for the optional whisper-server transcription engine. |
| `INFERENCE_ALLOW_INSECURE_NO_AUTH` | `false` | Fail-closed development escape hatch; production startup requires the key. |
| `MAX_CONCURRENT_REQUESTS` | `1` | Active inference slots. |
| `MAX_QUEUE_SIZE` | `8` | Waiting requests; the active generation is tracked separately. |
| `MAX_LOADED_MODELS` | `1` | Backend-side loaded models. |
| `MEMORY_BUDGET_GB` / `MEMORY_HEADROOM_GB` | `10` / `1.0` | Runtime/admission RAM budget and safety headroom. |
| `MODEL_MEMORY_ESTIMATE_GB` | `0` | Optional operator supplied minimum model/runtime memory estimate; `0` uses GGUF weights plus calculated KV. |
| `BACKEND_HTTP_TIMEOUT_SECONDS` | `600` | Backend (Ollama/llama.cpp) request timeout. |
| `QUEUE_TIMEOUT_SECONDS` | `90` | Waiting time before an unslotted request is rejected. |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | Embedding request timeout. |
| `CHAT_TIMEOUT_SECONDS` | `1800` | Non-streaming chat timeout (env-honored; code default 1800). |
| `STREAM_TIMEOUT_SECONDS` | `300` | Maximum wait for the next upstream streaming chunk (idle timeout); total generation may run longer while chunks continue arriving. |
| `SHUTDOWN_TIMEOUT_SECONDS` | `30` | Graceful-shutdown bound for the scheduler. |
| `MODEL_REFRESH_SECONDS` | `15` | Model-state refresh cadence. |
| `CIRCUIT_FAILURE_THRESHOLD` / `CIRCUIT_RECOVERY_SECONDS` | `3` / `15` | Circuit breaker thresholds. |
| `OLLAMA_URL` † | `http://ollama:11434` | Backend base URL. |
| `LLAMACPP_URL` | *(empty)* | Optional llama.cpp backend URL. |
| `LLAMACPP_MANAGED` † | `false` | Launch and supervise a local llama-server child. |
| `LLAMACPP_MODEL` † / `LLAMACPP_ALIAS` † | `~/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf` / `gemma3-4b` | Native managed mode GGUF file or first split shard, and public model ID. |
| `LLAMA_MODEL` † | `/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf` | Containerized engine's GGUF path **inside** the container (`/models/...`). Empty auto-selects the first GGUF; pin it to skip incompatible or split models. |
| `LLAMACPP_MODEL_MAP` | *(empty)* | Optional `id=/path/model.gguf;id2=/path/other.gguf` profiles for managed model switching. |
| `MODEL_DIRECTORY` † | `~/models` | Host directory mounted at `/models` in the engine container; also the recursive scan root for native managed mode. `~` is expanded to the OS home. |
| `LLAMACPP_THREADS` † / `LLAMACPP_BATCH_THREADS` † | physical cores | Generation and prompt-processing CPU threads; defaults avoid SMT oversubscription. |
| `LLAMACPP_BATCH_SIZE` † / `LLAMACPP_UBATCH_SIZE` † | `512` / `128` | llama.cpp logical batch and micro-batch; larger values trade memory for prefill throughput. |
| `LLAMACPP_PARALLEL` † | `1` | llama-server slots; keep `MAX_CONCURRENT_REQUESTS <= LLAMACPP_PARALLEL`. |
| `LLAMACPP_GPU_LAYERS` † | `0` | Layers offloaded to a GPU build; `99` offloads everything on a discrete GPU. |
| `LLAMACPP_DRAFT_MODEL` † | *(empty)* | Optional speculative-decoding draft GGUF path; enables `--draft-model` when the build supports it. |
| `LLAMACPP_DRAFT_MAX_LEN` † / `LLAMACPP_DRAFT_MIN_LEN` † | `5` / `5` | Speculative-decoding draft sampling bounds; emitted only when a draft model is configured. |
| `LLAMACPP_DRAFT_CTX_SIZE` † | `0` | Optional speculative-decoding draft context size; emits `--draft-ctx-size` only when set. |
| `LLAMACPP_JINJA` † | `true` | Use the model's own chat template (tool calls, roles, reasoning extraction). |
| `LLAMACPP_METRICS` † | `true` | Expose llama-server's Prometheus endpoint (slot/cache/token telemetry). |
| `LLAMACPP_MLOCK` † | `false` | Lock model weights in RAM on CPU workstations; avoid on memory-constrained hosts. |
| `LLAMACPP_REASONING_FORMAT` † | *(empty)* | `auto`, `none` or `deepseek`; separates reasoning from content in streamed deltas. |
| `LLAMACPP_ROPE_SCALING` / `LLAMACPP_ROPE_SCALE` | *(empty)* / `0` | Optional native managed-mode RoPE extension (`linear` or `yarn` with a factor). The default Gemma-3-4B profile needs none (native 128K window). |
| `LLAMACPP_POOLING` / `EMBEDDING_MODEL` † | `mean` via `LLAMA_EXTRA_ARGS` / `nomic-embed-text` (providers mode) | Embedding pooling mode and public embedding model ID. In providers mode embeddings use the dedicated nomic engine; legacy single-engine mode serves them from the small engine. |
| `LLAMACPP_CACHE_PROMPT` † / `LLAMACPP_CACHE_RAM_MIB` † | `true` / `0` | Prompt-cache switch and optional RAM bound. |
| `LLAMACPP_CACHE_REUSE` † | `0` | Minimum chunk size (tokens) for prefix reuse between related prompts. |
| `LLAMACPP_CACHE_TYPE_K` † / `LLAMACPP_CACHE_TYPE_V` † | *(empty)* | Optional quantized KV cache types; llama.cpp requires flash attention for quantized caches. |
| `LLAMACPP_STARTUP_TIMEOUT_SECONDS` † | `300` | Health-gate deadline for loading a large GGUF. |
| `LLAMACPP_EMBEDDINGS` † | `false` | Enable llama.cpp embedding mode only when the configured model/profile supports it. Ollama embeddings stay enabled by default. |
| `LLAMACPP_RESTART_ENABLED` † / `LLAMACPP_MAX_RESTARTS` † | `true` / `5` | Bounded recovery after unexpected child exits. |
| `OLLAMA_KEEP_ALIVE` † | `30m` | Backend model residency. |
| `MAX_CONTEXT_LENGTH` | `262144` | Hard context cap applied before queue admission. |
| `MAX_OUTPUT_TOKENS` | `32768` | Default and maximum configured output budget; prompt plus output must fit context. Client requests above the cap are clamped to it rather than rejected. |
| `MAX_EMBEDDING_BATCH_SIZE` | `64` | Inputs per embedding batch. |
| `INFERENCE_CPUS` / `INFERENCE_MEMORY_LIMIT` | `0.4` / `1g` | Gateway container CPU/memory caps (constrained-host profile). |
| `OLLAMA_CPUS` / `OLLAMA_MEMORY_LIMIT` | `1.5` / `8g` | Backend container CPU/memory caps (constrained-host profile). |
| `MIN_FREE_DISK_GIB` † / `MIN_AVAILABLE_RAM_GIB` † | `10` / `1` | Watchdog thresholds. |

### Multi-provider configuration

Typed providers are opt-in. Leave `INFERENCE_PROVIDERS_CONFIG` unset to keep the legacy
single-backend stack described above. To use local llama.cpp together with a remote
OpenAI-compatible provider:

```bash
cp config/providers.example.yaml config/providers.yaml
chmod 600 .env
chmod 644 config/providers.yaml
# Edit config/providers.yaml; set OPENAI_API_KEY in .env.
docker compose -f docker-compose.yml -f docker-compose.providers.yml up -d --build
```

The provider override mounts `config/providers.yaml` read-only at
`/etc/jarvis/providers.yaml` inside the gateway. `INFERENCE_PROVIDERS_CONFIG_HOST` can point at a
different host path. Keep `.env` at `0600`, but keep the provider YAML at `0644`: the gateway runs
as UID 10001 and cannot read a `0600` file owned by the host user. Secrets are never stored in the
YAML: use `api_key_env` (for example `OPENAI_API_KEY`) or a read-only `api_key_file` mount.

Provider behavior:

- `required: true` (the default) means the provider gates `/ready`. Set `required: false` for
  optional providers. An optional provider being unhealthy, having an open circuit, or missing
  upstream models never makes `/ready` return 503: `/ready` still returns HTTP 200 with
  `"status": "ready"` and `"degraded": true`, naming the provider in
  `optional_unhealthy_providers` and its routes in `unavailable_models`. Those routes are absent
  from `missing_models` and `unhealthy_providers`, which are reserved for required providers.
- A required provider's route is considered usable if it has a capability-compatible fallback on
  a healthy provider. Chat fallbacks must advertise `chat`; streaming fallbacks must advertise
  `streaming`. Only safe pre-generation failures replay; timeouts, ambiguous generation errors,
  and streams never fall back.
- On startup each provider's `/v1/models` (or Ollama `/api/tags`) catalog is discovered. A required
  route whose upstream model is missing makes `/ready` report `models_missing` unless a fallback
  is usable; an optional route with the same problem only appears in `unavailable_models`.
  `/v1/providers` shows each provider's `required` flag, and `/v1/models` still lists every
  configured route regardless of its runtime availability.
- `timeout_seconds` bounds a provider request; `connect_timeout_seconds` bounds connection setup
  for Ollama, llama.cpp, and OpenAI-compatible providers. Both can be set per provider.
- `/v1/models` lists every configured public route, including embedding-only models. Capabilities
  and provider ownership remain available in `/v1/capabilities` and `/v1/providers`.
- Model `capabilities` use a canonical vocabulary: `chat`, `streaming`, `embeddings`, `tools`,
  `structured_output`, `vision`, `image_generation`, `audio_speech`, `audio_transcription`.
  Provider-specific aliases such as `function_calling`, `json_mode`, `image`, `tts` and `stt` are
  normalized when the provider document is parsed, including fallback compatibility checks, so
  clients always see the same names.

Manual smoke test against a real OpenAI-compatible endpoint (set the model ID to one configured in
`config/providers.yaml`):

```bash
curl -sS https://api.openai.com/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Reply with OK"}]}'
```

Then send the same request to the gateway URL with `INFERENCE_API_KEY` and the public model ID.
`bash scripts/test_provider_container.sh` performs the automated container-startup check with a
mounted YAML and no external provider.

`MAX_REQUEST_BODY_MIB` (default `8`) bounds request-body size and is enforced before validation;
prompts that do not fit the effective context are rejected with `CONTEXT_LIMIT_EXCEEDED` at admission.

### Native Linux llama.cpp workstation

Install the build tools and OpenBLAS on Ubuntu, then build llama.cpp’s official server target:

```sh
sudo apt update
sudo apt install -y build-essential cmake git libopenblas-dev
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
cmake -S /tmp/llama.cpp -B /tmp/llama.cpp/build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
cmake --build /tmp/llama.cpp/build --config Release --target llama-server -j "$(nproc)"
sudo install -m 0755 /tmp/llama.cpp/build/bin/llama-server /usr/local/bin/llama-server
```

The official [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)
documents CPU/BLAS options. Copy
`.env.workstation.example` to `.env`; it already pins the Gemma-3-4B Q4_K_M GGUF, its
`gemma3-4b` alias and the native 128K context. Tune memory/threads to fit the workstation.
For split GGUFs, point the model
path at the first shard (the `...00001-of-....gguf` file); llama.cpp resolves the sibling shards.

Install and launch the gateway natively:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
set -a
. .env
set +a
uvicorn inference.main:app --host "$INFERENCE_HOST" --port "$INFERENCE_PORT"
```

With `LLAMACPP_MANAGED` enabled in `inference/config.py`, the gateway starts only the child process it created, sends its
output to `LLAMACPP_LOG_FILE`, checks `/health` before serving, restarts that child after an
unexpected exit up to `LLAMACPP_MAX_RESTARTS`, and terminates that child during shutdown. It probes
the executable's `--help` output before using optional flags. Startup reads GGUF context and KV
metadata and rejects contexts beyond the declared (or explicitly RoPE-scaled) model context or
estimated memory beyond the configured budget and headroom. Incomplete KV metadata is rejected
rather than treated as a safe estimate. The default Qwen3.5-9B profile's native 262144-token
window needs no `LLAMACPP_ROPE_SCALING`; set `yarn` with a factor only for models whose trained
window is shorter than `MAX_CONTEXT_LENGTH`. It never discovers, adopts or signals an independently started `llama-server`.
Leave `LLAMACPP_MANAGED` off and set `LLAMACPP_URL` (env-honored) to use an externally supervised server. The
default Ollama deployment remains unchanged.

For multiple manually registered GGUFs, configure `LLAMACPP_MODEL_MAP` with semicolon-separated
`public-id=/path/to/model.gguf` pairs; runtime switching is serialized and rejected while requests are
active or queued. Runtime
switching is serialized and rejected while requests are active or queued. Authenticated operators
can inspect `/v1/model-registry`, `/v1/runtime/status`, `/v1/runtime/capabilities`, and
`/v1/models/{id}`; load and unload use `POST /v1/models/{id}/load` and `/unload`. Discovery reports
on-disk models separately from registered, available and loaded models. Optional flags and cache
telemetry are reported honestly; cache hit counts are not inferred.

Example OpenAI-compatible client settings use base URL `http://127.0.0.1:8080/v1`, the model ID
from the served alias (runtime default model), and `INFERENCE_API_KEY` as the API key. For a direct smoke check:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $INFERENCE_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma3-4b","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":32}'
```

Managed llama.cpp estimates memory from GGUF file size, architecture-specific KV and recurrent
state metadata, configured cache limits, and estimated batch/compute/runtime reserves. Runtime
status reports each component and observed child RSS separately; these estimates are not actual or
guaranteed process consumption. Missing or inconsistent Qwen3-Next hybrid metadata fails admission
because a conventional all-attention estimate would be misleading. Context admission uses llama.cpp's
rendered-chat token-count endpoint when supported; otherwise the JSON UTF-8 byte-length heuristic
is explicitly an estimate, and backend usage remains the actual usage when provided.
`MAX_CONTEXT_LENGTH` is the per-request context. Managed mode sizes llama-server's total context
pool as `MAX_CONTEXT_LENGTH * LLAMACPP_PARALLEL`, so each configured slot retains the requested
per-request context and memory admission accounts for every slot.

Engine tuning compared with direct `llama-server` use:

- `--jinja` (default on) keeps the model's chat template, which is what makes tool calling,
  role handling and reasoning separation behave like other OpenAI-compatible engines. Disabling it
  is advertised as a degraded configuration at startup.
- Token accounting asks the engine for a terminal usage chunk on every stream, so the gateway can
  meter completion tokens even when the client did not set `stream_options.include_usage`; the
  usage-only chunk is forwarded only to clients that opted in.
- Exact tokenizer-based context admission is only performed near the window (80% or more of the
  context plus output budget). Shorter prompts use the heuristic and skip the extra engine
  round-trip, which keeps time-to-first-token low for long conversations.
- Model discovery caches parsed GGUF headers by path, size and modification time and skips
  materialising tokenizer vocabulary arrays, so registry and status endpoints no longer re-parse
  every model on each request (a 150k-token vocabulary alone costs ~20 ms per scan).
- Gateway concurrency is a queueing knob, not a promise of engine parallelism. The default profile
  intentionally uses `MAX_CONCURRENT_REQUESTS=4` with `LLAMACPP_PARALLEL=1`: the gateway accepts a
  short burst while the single engine slot pipelines requests. Managed mode warns about a mismatch
  because its admission path has different timeout behaviour. Raising `LLAMACPP_PARALLEL` is only
  worthwhile after measuring p95 TTFT, aggregate tokens/s and memory use on the target host. The
  Compose fallback is one slot; set `LLAMACPP_PARALLEL` explicitly when a measured profile justifies it.
- Managed mode binds `llama-server` to loopback by default. The engine has no authentication of its
  own, so binding it to a public interface bypasses gateway auth, admission and queueing.

CPU-only performance tuning (applies to both native managed mode and the default Compose profile):

- Set `LLAMACPP_DRAFT_MODEL` to a small distilled GGUF (for example a 1.5B or 3B draft of the target
  model) to enable speculative decoding. It maps to `--spec-draft-model` on current llama.cpp builds
  and falls back to `--draft-model` on older ones; unsupported flags are skipped with a warning.
  Draft-then-verify sampling is the largest single lever for CPU-only token generation (often 2-3x
  on supported models).
- Tune `LLAMACPP_DRAFT_MAX_LEN` (default 5) and `LLAMACPP_DRAFT_MIN_LEN` (default 5) when a draft
  model is configured; they map to `--spec-draft-n-max` / `--spec-draft-n-min` with legacy fallbacks.
  Raise the draft horizon for longer generations, or raise the minimum draft length when the draft
  model is high quality enough to skip early verification cycles.
- Keep `LLAMACPP_CACHE_TYPE_K` / `LLAMACPP_CACHE_TYPE_V` at a quantized type such as `q8_0` with
  `LLAMACPP_FLASH_ATTENTION=true`; quantized KV halves cache memory bandwidth, which speeds both
  prefill reuse and decode. The container entrypoint also enables flash attention automatically
  when a quantized KV type is configured.
- Keep `LLAMACPP_CACHE_PROMPT=true` and raise `LLAMACPP_CACHE_REUSE` (tokens) for agent workloads
  that share prefixes across turns.
- Thread defaults use physical cores clamped by the container CPU quota and affinity, avoiding SMT
  oversubscription. Raise `LLAMACPP_BATCH_SIZE` / `LLAMACPP_UBATCH_SIZE` only after measuring memory
  headroom; larger logical batches improve prefill SIMD utilization at the cost of batch buffers.
- `MAX_CONTEXT_LENGTH` defaults to 262144. The engine is started with
  `--ctx-size MAX_CONTEXT_LENGTH * LLAMACPP_PARALLEL`, so each slot retains the configured context.

In the default Compose profile these values are passed from `.env` into the `llama-server` container
by `docker-compose.yml`, and the entrypoint capability-probes every optional flag. Use
`LLAMA_EXTRA_ARGS` for engine flags that do not have a corresponding `LLAMACPP_*` setting. The
engine port is published on loopback only; the authenticated gateway remains the sole client entry
point. Resource limits are derived from `LLAMACPP_THREADS` and `MEMORY_BUDGET_GB`.

Run `bash scripts/benchmark.sh` before and after tuning. The harness sends a reproducible prompt
and reports total latency, TTFT, prompt tokens per second to first token, decode tokens per second,
aggregate output throughput, per-sample results and best-effort host telemetry (CPU topology,
frequency, RAM availability and temperatures when exposed by psutil). It uses actual token counts
from the gateway's terminal usage event rather than estimating token counts from characters.

Configure a run with environment variables, for example:

```bash
PROMPT_CHARS=16000 MAX_TOKENS=512 REQUESTS=3 WARMUP_REQUESTS=1 CONCURRENCY=1 \
  OUTPUT_JSON=benchmark-16k.json bash scripts/benchmark.sh
```

`PROMPT_CHARS` controls approximate input size; the report records actual `prompt_tokens`. Use
separate runs for short prompts, realistic coding-agent prompts and long-context prompts. Keep
concurrency at 1 while tuning single-request latency, then test 2+ only to measure queueing and
aggregate throughput. Compare runs with the same model, prompt size, output limit, cache state and
thermal conditions. The script exits non-zero if any sample fails.

The constrained Ollama example is [.env.constrained-homelab.example](.env.constrained-homelab.example).
It keeps 8K context, one active generation and the standalone Ollama backend. The installer creates
`.env` only when absent, so upgrades do not overwrite user configuration; keep a backup of `.env`
before editing it. For rollback, restore the previous revision and `.env`, then run
`./deploy-full.sh`; mounted GGUF files are preserved.

## Production and constrained-host profiles

Recommended CPU-only VM for comfortable headroom:

- 8 vCPU
- 56 GiB RAM for the engine
- llama-server: up to 8 CPU / 56 GiB RAM
- Gateway: up to 0.40 CPU / 1 GiB RAM

Constrained 2-vCPU / 10-GiB hosts (such as a small homelab VM) should retain the lower defaults in
`.env.example`: Ollama 1.5 CPU / 8 GiB and gateway 0.4 CPU / 1 GiB. Do not copy the larger production
CPU limits onto a 2-vCPU VM without benchmarking and host-headroom checks.

The default `MAX_LOADED_MODELS=1` is intentionally conservative. The default profile loads only
`gemma3-4b` on the small engine (embeddings via the dedicated nomic engine in providers mode;
`--embedding --pooling mean` retained on the small engine for legacy single-backend mode). Benchmark any second
model on the actual VM before raising this limit, because weights and 256K KV memory compete for
the engine budget. For higher embedding volume, use the opt-in dedicated-engine profile below.

For CPU-only deployments, `MAX_CONTEXT_LENGTH` defaults to 262144 and request-level `num_ctx` overrides
above that cap are rejected before queue admission. llama.cpp caps a model at its native
training window; the default Qwen3.5-9B profile is natively trained to 262144 tokens, so no
RoPE/YaRN scaling is applied. `MAX_EMBEDDING_BATCH_SIZE` defaults to 64 inputs per
request to bound memory and latency; split larger ingestion jobs into smaller batches. Raise either
limit only after measuring peak RAM and throughput on the target VM.

Both profiles preserve:

- One active generation
- One loaded model
- Queue size 8 waiting requests (active generation is separate)
- Context length 262144
- Ollama keep-alive 30 minutes

Configured models:

- `gemma3-4b` — default automation model (Gemma-3-4B Q4_K_M, native 128K context, reasoning off; llama-small-server)
- `nemotron-30b-a3b` — on-demand coding model (MoE, compose profile `moe`; llama-moe-server)
- `qwen3:1.7b`, `qwen3:4b`, `qwen3:8b` — optional legacy Ollama profiles, not loaded by default
- embeddings — `nomic-embed-text` dedicated engine with `mean` pooling

### Swapping the small-engine model

The model id lives in exactly two deployment files (tests read it from
`settings`, docs mention it descriptively):

1. `docker-compose.yml` → `llama-small-server`: `LLAMA_MODEL=/models/<dir>/<file>.gguf`,
   `LLAMA_ALIAS=<id>`, `LLAMA_CTX_SIZE=<native context>`.
2. `config/providers.yaml` (deployment-local, gitignored; copy the example):
   the `models.<id>` route (`provider: local`, `upstream_model: <id>`,
   `context_length`) and the `default`/`automation` aliases.

Then recreate the engine and **explicitly restart the gateway** (Compose does
not recreate a container when only a mounted file changes):

```sh
docker compose up -d --no-deps llama-small-server
docker restart jarvis-inference
curl -s -H "Authorization: Bearer $INFERENCE_API_KEY" http://127.0.0.1:8080/ready
```

`models/manifest.yaml` records the reviewed GGUF digest and its context.

### Optional dedicated embedding engine

The shared GGUF is intentionally kept for low-volume embeddings. If retrieval volume grows, add a
small dedicated engine without changing the chat default:

```bash
cp config/providers.example.yaml config/providers.yaml
chmod 644 config/providers.yaml
# In .env: NOMIC_EMBEDDING_GGUF=/models/<nomic-embed-text-GGUF-filename>
docker compose -f docker-compose.yml up -d --build
```

This starts `jarvis-embed-server` on loopback port 8082 (2K context, `mean` pooling) and switches
the gateway to provider routing: chat still goes to `gemma3-4b`, embeddings go to
`nomic-embed-text`. The embedding provider is optional, so a temporary outage degrades `/ready`
without taking chat down. Unset `INFERENCE_PROVIDERS_CONFIG` to return to the shared-model default.

## Optional illustration engine (sd-server)

`docker-compose.yml` also defines `sd-server`: a CPU-capped
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) server
(SDXL-Turbo Q4_0 GGUF, 512×512, 4 steps) for on-demand editorial illustrations.
Place the GGUF at `~/models/stable-diffusion/sdxl_turbo-q4_0.gguf`, set the
same `SD_SERVER_API_KEY` in this deployment's `.env` and in the consuming
service's environment (the entrypoint passes `--api-key`; unauthenticated
calls get 401), then `docker compose up -d sd-server`. It publishes on
`${SD_BIND_HOST:-0.0.0.0}:${SD_SERVER_PORT:-8095}` (8084 is commonly SearXNG;
set `SD_BIND_HOST=127.0.0.1` for a local-only posture) hard-capped at 6 CPUs so
LLM inference always wins contention on shared hosts; benchmarked at
~44s/image under load at 6 threads. Consumers reach it cross-VM via a
configurable URL (Newsroom: `SD_SERVER_URL`, mirroring `INFERENCE_BASE_URL`).

## Optional speech engines (tts-server / whisper-server)

Compose profile `audio` defines two CPU-capped engines so the gateway can serve
speech without embedding model runtimes:

- `tts-server` - OpenAI-compatible `POST /v1/audio/speech`. Uses Piper when
  `PIPER_MODEL_PATH` points at a mounted voice model, otherwise espeak-ng.
  Returns WAV by default; MP3/Opus/AAC/FLAC are converted with FFmpeg.
- `whisper-server` - OpenAI-compatible `POST /v1/audio/transcriptions` around
  whisper.cpp. Mount a GGML model and set `WHISPER_MODEL_PATH`; the image builds
  `whisper-cli` from source.

Start them and rebuild the gateway:

```bash
# In .env: TTS_SERVER_API_KEY=..., WHISPER_SERVER_API_KEY=...
docker compose --profile audio up -d --build tts-server whisper-server jarvis-inference
```

The gateway exposes `POST /v1/audio/speech`, `POST /v1/audio/transcriptions`
and `GET /v1/inference/audio-status`. Routes live in `config/providers.yaml` as
`speech-local` (alias `speech`) and `whisper-local` (alias `transcription`).
Requests still go through tenant auth, scheduler admission and run accounting.
The engines are optional (`required: false`); when they are not running, audio
routes are simply unavailable and `/ready` is unaffected. Keep FFmpeg video
composition in the consuming media service, not in this gateway.

## Queueing and CPU-only operation

The gateway intentionally runs one generation at a time on small CPU-only hosts. A bounded waiting
queue prevents unbounded work accumulation; `QUEUE_TIMEOUT_SECONDS` controls how long a request
waits for a slot (default: 90 seconds), while `MAX_QUEUE_SIZE` bounds waiting requests separately from
the active inference slot. Queue-depth telemetry counts waiting requests, not the active
generation. Queue timeout and queue-full responses are explicit pre-generation rejections and include
`Retry-After` guidance. Clients must not retry ambiguous generation/read timeouts because the backend
may already have executed the request.

Backend model-state refreshes occur only after a request owns the inference slot, avoiding redundant
concurrent refresh work while another generation is active. Increasing the queue deadline improves
tolerance to normal long generations; it does not increase throughput.

## Embedding efficiency

Embedding requests are sent to Ollama as a batch rather than one HTTP request per text. Response order
is preserved, incomplete batches fail explicitly, and an empty batch performs no backend request.
Batching reduces request overhead; it does not claim to eliminate embedding compute.

## Reasoning models

Qwen3-family models emit reasoning (`thinking`) by default, which silently consumes the completion
budget before any answer text. The gateway takes explicit control:

- `POST /v1/chat/completions` accepts `think: true|false`. Omitted requests default to
  `OLLAMA_DEFAULT_THINK` (default `false`). With thinking disabled, CPU decode throughput drops no
  tokens on reasoning and answers start immediately.
- When `think: true` is requested, reasoning is surfaced as `reasoning_content` (OpenAI-style) in
  non-streaming `choices[0].message` and in streaming deltas; `content` only fills for the
  post-thinking answer.
- CPU tune note: set `OLLAMA_NUM_THREADS` to the P-core count (e.g. 8 on an i7-14700). More threads
  slow decode down because throughput is memory-bandwidth bound. Measured: qwen3:4b ~26 tok/s,
  qwen3:8b ~14 tok/s at 8 threads.

## Deployment lifecycle

All commands below are run from the repository root on the dedicated inference VM.

### 1. First deployment

Install Docker Engine and Docker Compose v2 first, then:

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
cp .env.example .env
chmod 600 .env
```

For a dedicated inference VM serving Jarvis or AI Stack from another VM, configure:

```env
INFERENCE_BIND_ADDRESS=0.0.0.0
INFERENCE_API_KEY=<long-random-secret>
```

Keep TCP 8080 restricted to trusted private-network clients. Ollama port 11434 must remain internal.

Run the idempotent installer:

```bash
./deploy-full.sh
```

Verify:

```bash
docker compose ps
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready
curl -sS -H "Authorization: Bearer $INFERENCE_API_KEY" http://127.0.0.1:8080/v1/capabilities
```

From a remote Jarvis/AI Stack VM:

```bash
curl -sS http://<INFERENCE_VM_IP>:8080/ready
```

### 2. Pull the latest changes

The installer does not replace your `.env`. Before updating:

```bash
cd ~/docker/jarvis-inference
git status
git pull --ff-only
```

If `git status` shows local source changes, stop and review them before pulling. Never use
`git reset --hard` unless you intentionally want to discard local changes.

### 3. Re-deploy after pulling changes

Use the same installer:

```bash
./deploy-full.sh
```

It validates Compose, rebuilds the gateway, starts the services, ensures configured Ollama models
exist, waits for readiness, and runs smoke checks.

For a source-only gateway change, you can rebuild/recreate just the gateway:

```bash
docker compose build --pull jarvis-inference
docker compose up -d --force-recreate jarvis-inference
```

Do not remove the Ollama volume during normal redeployment; otherwise the models will need to be
downloaded again.

### 4. Normal operations

Check status:

```bash
docker compose ps
```

View gateway logs:

```bash
docker compose logs --tail=200 jarvis-inference
```

View llama-server logs:

```bash
docker compose logs --tail=200 llama-server
```

Follow logs:

```bash
docker compose logs -f jarvis-inference
```

Restart only the gateway:

```bash
docker compose restart jarvis-inference
```

Restart the engine:

```bash
docker compose restart llama-server
```

Restart both services:

```bash
docker compose restart llama-server jarvis-inference
```

#### Changing the mounted model while the stack is running

`llama-server` loads exactly one GGUF when its process starts. The gateway's
`/v1/models/{id}/load` and `/unload` endpoints require native managed mode
(`LLAMACPP_MANAGED` enabled in `inference/config.py`), which the default Compose stack does not use because
the engine runs in its own container. Therefore there is **no hot swap**: restart the engine
container after changing the model. The gateway itself normally does not need a restart.

1. Put the new GGUF in the host `MODEL_DIRECTORY` (`./models` by default, `~/models` in the shipped
   `.env`):

   ```bash
   cp /path/to/new-model.gguf ~/models/
   ```

2. Pin the file when more than one GGUF is mounted. `docker-compose.yml` forwards `LLAMA_MODEL`, and
   the entrypoint otherwise picks the first path in sorted order with a warning. Export the path
   before recreating:

   ```bash
   export LLAMA_MODEL=/models/new-model.gguf
   ```

3. Recreate the engine container:

   ```bash
   docker compose up -d --force-recreate llama-server
   ```

   If the environment and mounted files did not change, a plain restart is enough:

   ```bash
   docker compose restart llama-server
   ```

4. Verify:

   ```bash
   curl -s http://127.0.0.1:8081/health
   curl -s http://127.0.0.1:8080/ready
   ```

The gateway refreshes its catalog every `MODEL_REFRESH_SECONDS` (15s), so the same alias recovers
automatically. If you also change the public model identity, update `LLAMACPP_ALIAS` in `.env` and
recreate both services:

```env
LLAMACPP_ALIAS=new-model
```

```bash
docker compose up -d --force-recreate llama-server jarvis-inference
```

### 5. Shut down the inference stack

To stop the containers while preserving models and configuration:

```bash
docker compose stop
```

To stop and remove the containers/network while preserving the named Ollama model volume:

```bash
docker compose down
```

This is the preferred shutdown before VM maintenance or reboot.

Start again without rebuilding:

```bash
docker compose up -d
```

### 6. Full cleanup

For a normal application cleanup, use:

```bash
docker compose down
```

This removes containers and the Compose network but **does not remove the Ollama model volume**.

To deliberately remove the downloaded models as well:

```bash
docker compose down -v
```

This is destructive: all Ollama model data in the Compose volume will be deleted and the next
deployment will download the models again.

Do not run `docker system prune --volumes` as part of routine maintenance because it can remove
unrelated Docker resources.

### 7. Complete removal from the VM

If the inference VM is being retired and you want to remove the application, containers, network,
and model volume:

```bash
cd ~/docker/jarvis-inference
docker compose down -v
cd ..
rm -rf jarvis-inference
```

Back up the production `.env` securely before doing this if the VM may need to be rebuilt.

### 8. Recovery after a VM reboot

Docker should restart the Compose services according to the Compose restart policy. Verify:

```bash
cd ~/docker/jarvis-inference
docker compose ps
curl -sS http://127.0.0.1:8080/ready
```

If the stack did not start:

```bash
docker compose up -d
```

If the gateway image or source needs rebuilding:

```bash
./deploy-full.sh
```

### 9. Troubleshooting remote connection refused

On the inference VM:

```bash
docker compose ps
hostname -I
```

The gateway should show a publication similar to:

```text
0.0.0.0:8080->8080/tcp
```

Check the bind setting:

```bash
grep '^INFERENCE_BIND_ADDRESS=' .env
```

For cross-VM access it should be:

```env
INFERENCE_BIND_ADDRESS=0.0.0.0
```

Then recreate the gateway:

```bash
docker compose up -d --force-recreate jarvis-inference
```

From the client VM:

```bash
curl -sS http://<INFERENCE_VM_IP>:8080/ready
```

If local readiness works but remote access fails, check the VM firewall and private-network routing.
Do not expose port 11434.

## Operations

From the repository root:

```bash
docker compose ps
docker compose logs --tail=100 jarvis-inference
docker compose logs --tail=100 ollama
docker compose restart jarvis-inference
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/ready
```

For a remote client, use the VM's private IP instead of 127.0.0.1 and include the inference API key
for authenticated endpoints.

Upgrade the application:

```bash
git pull --ff-only
./deploy-full.sh
```

This rebuilds the gateway while preserving the Ollama model volume.

## Model integrity

`models/manifest.yaml` is the deployment model record. The default `gemma3-4b` entry pins
the reviewed Q4_K_M GGUF SHA-256 and its 131072-token context. Model digest changes should be reviewed
deliberately rather than silently accepted.

The installer ensures the configured model names exist, but it does not overwrite the manifest digest
automatically.

## Security

- Loopback binding is the default.
- Remote binding is explicit through `INFERENCE_BIND_ADDRESS`.
- Remote deployments require `INFERENCE_API_KEY`.
- Ollama is not exposed outside the Docker network.
- Gateway runs non-root with a read-only filesystem and no-new-privileges.
- Production container images are pinned by digest.
- Docker logs have bounded rotation.
- CI includes tests, security scanning and release checks.

## Development

```bash
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q --cov=inference --cov-report=term-missing --cov-fail-under=70
```

For versioning policy, the pre-release checklist and manual publication retries, see
[docs/releasing.md](docs/releasing.md).

## Operational validation

A target-host validation surface is available under `scripts/world_class_check.sh`, `scripts/benchmark.sh`
and `scripts/soak.sh`. Production certification requires retained benchmark/soak evidence on the actual
inference VM; CI alone is insufficient.

## Troubleshooting

| Symptom | Likely cause / check |
| --- | --- |
| `docker compose ps` shows `jarvis-inference` unhealthy | Gateway healthcheck probes `/ready`, which is backend-aware; check Ollama first with `docker compose logs ollama`. |
| `429` / queue rejection with `Retry-After` | Queue timeout or queue-full; `QUEUE_TIMEOUT_SECONDS` / `MAX_QUEUE_SIZE` are explicit pre-generation rejections. |
| `400 CONTEXT_LIMIT_EXCEEDED` | Prompt exceeds the effective context window; reduce context or raise `MAX_CONTEXT_LENGTH` deliberately. |
| `413 REQUEST_TOO_LARGE` | Request body exceeds `MAX_REQUEST_BODY_MIB`; split large payloads. |
| Backend connection errors | Circuit breaker tripped (`CIRCUIT_FAILURE_THRESHOLD`); recovery after `CIRCUIT_RECOVERY_SECONDS`. |
| Auth failures on smoke checks | Set `INFERENCE_API_KEY` and send `Authorization: Bearer ...`; remote binding requires the key. |

## Contributing

Contributions are welcome. Before opening a pull request:

1. Search existing issues and pull requests.
2. Open an issue for large API or behavioral changes.
3. Keep the gateway provider-neutral and dependency-light at runtime.
4. Add or update tests for behavior changes.

Before submitting a PR, run the development checks above plus `bash -n scripts/*.sh` and
`python scripts/write_certification_manifest.py certification-evidence.json` for the CI-equivalent
local gate.

## Support

Use GitHub Issues for reproducible bugs and focused feature requests, and GitHub Discussions for
questions and design discussion. Before opening an issue, read the README and the latest changelog, and
include your Python version, operating system, package version, and a minimal reproduction. Remove API
keys and sensitive trace content.

## License

Released under the [MIT License](LICENSE).
