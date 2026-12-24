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
