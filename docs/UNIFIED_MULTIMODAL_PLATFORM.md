# Unified multimodal task platform

## Status

This change establishes the canonical capability vocabulary and the first
vendor-neutral task/job schemas. It is the compatibility foundation for the
unified API; it does **not** claim that every asynchronous adapter or provider
is already wired into a worker. Existing OpenAI-compatible chat/embedding,
SD image, TTS and Whisper surfaces remain supported and unchanged.

## Product contract

AKRBYTE products should express intent (task kind, input, constraints and
metadata), not vendor-specific payloads. The stable task kinds are:

- Text: `chat`, `embedding`, `reranking`
- Understanding: `vision`, `ocr`
- Image: `image_generation`, `image_editing`
- Video: `video_generation`, `image_to_video`, `text_to_video`
- Audio: `audio_speech`, `audio_transcription`

`inference.task_contracts` defines the shared Pydantic request, constraints,
usage and job representation. Capability names in provider configuration are
normalized before routing and discovery.

## Execution policies

- `local_only`: never send inputs to a hosted provider.
- `hosted_only`: require a hosted provider.
- `prefer_local`: use local when capability and resource admission allow it.
- `prefer_hosted`: use hosted when policy and budget permit it.
- `hybrid`: allow a policy-controlled fallback between local and hosted.

A route must satisfy every requested capability. A fallback is eligible only
when it also satisfies every capability and the task's privacy/cost constraints.
No fallback should occur after an ambiguous provider timeout for a
non-idempotent generation unless the provider supports idempotency.

## Runtime and resource policy

llama.cpp remains the primary local language/vision runtime. SD/SDXL, Whisper
and TTS remain separate local service adapters. They must share gateway
admission, provider concurrency limits, cancellation and usage recording.

The scheduler must treat local CPU and memory as scarce shared resources:
reserve memory before model load, use physical cores/cgroup quota rather than
SMT thread count for defaults, keep modality-specific concurrency caps, and
reject or queue work before the host is saturated. Long-running video jobs
must not hold a synchronous HTTP request or an LLM generation slot.

## Job lifecycle target

`queued -> routing -> running -> succeeded | failed | cancelled`

Jobs require stable IDs, tenant/actor/source attribution, idempotency keys,
progress, timestamps, bounded retries, cancellation, expiry/retention and
durable storage. Worker execution must be decoupled from API process lifetime.
The task contract added here is the wire representation; durable worker
execution and API routes are subsequent integration work.

## Provider adapter requirements

Each adapter must declare supported capabilities, locality, input/output
limits, concurrency, timeout, cancellation semantics, idempotency support,
health checks and pricing metadata. The first external video adapters should
be provider-specific (for example Kling) behind this interface; do not pretend
that video generation is OpenAI-compatible just because the request is JSON.
Credentials must be environment or secret-file references, never config values.

## Cost, quotas and model selection

Record provider, model, tenant, task kind, units, estimated cost and billed cost
separately. Reserve budget before hosted work; settle actual usage on completion
and release reservations on failure/cancellation. Support per-tenant daily and
monthly spend caps in addition to existing request/token quotas.

Benchmark candidates per capability using quality, latency, throughput,
resource consumption and effective cost. Automatic selection must honor hard
constraints first; score only eligible routes. Persist benchmark provenance
and never silently change a `local_only` task to hosted.

## Batch and workflow composition

Batch/workflow jobs should be DAGs with bounded fan-out, dependency-aware
execution, per-step retry policy, cancellation propagation and aggregate
usage. A workflow must not bypass per-provider or per-tenant admission limits.

## Rollout sequence

1. Wire `TaskRequest` to an authenticated task API and durable job repository.
2. Add capability-aware policy routing and explicit local/hosted classification.
3. Move image, audio and video work to independently supervised workers.
4. Add video adapters, then provider pricing/reservation/settlement.
5. Add benchmark-driven selection and DAG batch execution.

The existing synchronous APIs remain compatibility surfaces throughout rollout.


## Implemented task API

The unified asynchronous surface is:
- `POST /v1/tasks` — submit a `TaskRequest`, returns HTTP 202 and a durable job id.
- `GET /v1/tasks/{job_id}` — poll state, progress, result, error and usage.
- `DELETE /v1/tasks/{job_id}` — cancel queued/running work.
- `GET /v1/capabilities` — discover provider/model capability declarations.
- `GET /v1/benchmarks` — inspect historical per-model success, median latency and throughput.
- `GET /v1/usage/budget` — inspect the authenticated tenant's spend budget.

Task jobs and their inputs are persisted in the configured SQLite shared store. Queued jobs are recovered after restart; jobs interrupted while running are marked failed with a retryable worker-restart error. Without `INFERENCE_SHARED_STORE`, persistence is process-local only and does not survive restart.

Supported built-in task adapters include chat, vision, embeddings, SD txt2img/img2img, TTS, Whisper transcription, OCR (via the bundled Tesseract sidecar by default, with a vision-capable chat route as fallback), LLM-assisted reranking, Kling/Runway/local text/image-to-video, and dependency-aware batch workflows. Batch input is `{ "steps": [{ "id": "step-id", "kind": "chat", "input": { ... }, "depends_on": [] }] }`; a value shaped as `{ "$ref": "step-id" }` injects a completed step's result. Maximum batch size is 32 steps.

Kling uses the current document API: POST `/text-to-video/{model}` or `/image-to-video/{model}`, then polls GET `/tasks?task_ids=...`. Configure a provider with `type: kling`, `base_url: https://api-singapore.klingai.com`, and `api_key_env: KLING_API_KEY`. The provider supports the model route's `upstream_model` as the Kling model slug.

## Privacy, scheduling and billing configuration

- `local_only` and `hosted_only` policies reject incompatible routes and disable chat fallback, preventing silent privacy-boundary crossings.
- Local tasks are admitted against the existing memory headroom guard and a CPU ceiling (request override via `max_cpu_percent`, default 90%). Local work waits briefly for headroom and then fails with `RESOURCE_PRESSURE` rather than overcommitting the host.
- Provider `max_concurrency` limits apply to Kling jobs; all task workers are bounded by the global inference concurrency and queue limits.
- Per-model optional price fields: `input_cost_per_million_tokens`, `output_cost_per_million_tokens`, `image_cost_usd`, `video_cost_per_second_usd`, and `audio_cost_per_second_usd`. These are operator-supplied prices; no provider price is assumed.
- `INFERENCE_TENANT_BUDGET_USD` accepts comma-separated `tenant=amount` entries, e.g. `tenant-a=25,tenant-b=100`. Reservations and settlement are transactional in the shared SQLite store. A task-level `max_cost_usd` rejects estimates above its cap. Configure model pricing to enforce accurate hosted spend estimates.
- Automatic selection uses capability declarations and historical benchmark records; with insufficient samples, policy locality is the deterministic cold-start preference.


Runway is also supported as a video provider. Configure `type: runway`, base URL `https://api.dev.runwayml.com`, and secret environment variable `RUNWAYML_API_SECRET`. The adapter submits to `/v1/text_to_video` or `/v1/image_to_video`, polls `/v1/tasks/{id}`, and sends the required `X-Runway-Version: 2024-11-06` header. Cancelling a running Runway job also requests provider-side task cancellation.

Local video is provided by the optional `local_video` provider, executed by
the standalone `wan-server` service (`scripts/wan_server.py`, compose service
`wan-server` with its own CPU/memory limits and HF cache volume) — the
gateway container is too small to host a Diffusers pipeline. Configure
`base_url: http://wan-server:8080` plus `model_path` (e.g.
`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`) and expose `text_to_video` /
`image_to_video` routes. With no `base_url`, the pipeline loads lazily
in-process (GPU hosts only). Large models require a compatible GPU and
sufficient VRAM for production quality; the provider is optional
(`required: false`) and does not affect CPU-only startup. The gateway image
includes the `.[video]` extra (CPU torch by default; rebuild with a CUDA
index on GPU hosts).

Task submission also accepts an optional HTTPS `callback_url`. The gateway rejects non-HTTPS URLs and targets resolving to non-public IP addresses, disables redirects, and sends a terminal job payload after completion or cancellation. Task inputs are deleted from the task-input store after terminal processing; job results and usage remain available for polling and audit. Shared SQLite claims use an atomic status transition so the same queued job is not executed twice by competing workers.
