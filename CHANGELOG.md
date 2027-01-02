# Changelog

## 0.9.1

### Changed
- Bump `jarvis-agent-core` pin to `0.25.1` (published PyPI release).
- Split `inference/shared_store.py` (previously ~1,476 lines) into cohesive modules behind the unchanged `SharedStore`/accessor public API: `shared_store_base` (schema/connection lifecycle), `shared_store_kv` (KV, counters, admission leases, sliding-window hits), `shared_store_tasks` (task/idempotency/lease/budget records), and `shared_store_runs` (durable run history/aggregation). No behavior change.

### Fixed
- Scheduler: fixed context-overflow compaction retry (correct `_compact_payload` signature, stream lease route context, per-route context admission/fallback payload preservation), streaming route capability enforcement, shared-store lease handling, circuit half-open trial token ownership, service-task sweeper budgets, embedding batch cancellation, cache-hit circuit mutation, and tenant attribution on cached/failed embeddings.
- Tasks/shared store: fixed unified-task service admission (double admission/deadlock and `route.semaphore`), cross-worker cancellation/lost updates/heartbeat, atomic queued-task claiming, terminal finalization idempotency, callback delivery retries, shared-admission lease leak, budget input validation (negative/NaN), batch usage aggregation/cost-known handling, provider-mode model status aggregation, and malformed-usage parsing.
- API/security: admin key now authenticates; shared-key admin separation enforced on runs/stats/tasks/operator routes; structured-output repair respects routing policy/tenant attribution and no longer forwards `request_id`; auth gate rejects unauthenticated requests before body parsing; upload body limits work per endpoint with streamed file forwarding; consistent OpenAI error envelopes and `Retry-After`; malformed tool/schema inputs return 400 instead of 500; verified tenant attribution on failures.
- Clients/modules: Anthropic/Gemini multi-tool message translation, frontier schema validation edge cases, local video pooled HTTP client/catalog, hosted video health/cancel behavior, whisper non-blocking transcription, TTS timeout handling, embedding-server idle refresh, WAN worker auth/body cap, and deployment `.env` model directory handling.
- Dashboard UI: fixed runtime tiles/engine fields, model role/workload tables, provider health/check age, request-mix aggregation, benchmark success/median cost, usage-budget states, auth 401/403 handling with clear admin/tenant notices (no stuck "Loading…" panels), request timeouts, error clearing after recovery, task polling/result/usage refresh and terminal error handling, client-side run filtering, image-playground validation and abort restoration, and copy fallback/run-detail actions.

- Runtime/deploy: gateway containers now mount the read-only model tree for metadata discovery (`MODEL_DIRECTORY=/models`), model metadata matches discovered GGUF files by route/upstream alias, packaged version is reported inside the image (`inference.__version__` kept in sync by release checks), batch task cost resolves local zero-cost routes, and task run records include failed-task error fields and OCR model attribution.

### Added
- Explicit request/connect timeouts on every active provider in the shipped provider configs, with effective timeout values exposed in `/v1/providers`; streaming chunk idle timeout is aligned at 1800s. Heavy Qwen3-Coder-30B (`coder`/`ik`) routing is disabled for CPU-only hosts; `coding`/`big_coding` roles route to the active small Gemma model and the coder container is stopped/not enabled by default.
- Semantic `FINANCE` model profile: full deployments map `finance` only to **Qwen3.5-4B Q4_K_M** on the dedicated `llama-finance-server` (always-on in the full stack, 8 GiB/8 CPU cap, ~3.4 GiB observed RSS, no cross-model fallback); the lightweight single-engine deployment declares the same route without a fallback and fails closed for FINANCE rather than using Gemma. Profile discovery (`/v1/profiles`, `/v1/capabilities`, `/v1/models`), finance capabilities, explicit `model: FINANCE`/`finance` and `profile`/`workload: finance` selection, profile-aware capability routing, finance safety guardrails (untrusted supplied data, no fabricated figures/citations, evidence separation, missing/contradictory-data reporting, no guaranteed returns, WealthOS deterministic-authority boundary), validated `finance_analysis`/`financial_extraction` schemas with fail-closed profile repair behavior, deterministic upstream table parsing (`POST /v1/finance/tables/parse`, markdown/CSV/TSV/aligned formats with source/missing/contradiction handling), and the expanded synthetic Finance evaluation suite (20 cases + tool probe across statement formats, multi-page documents, FX edge cases and Zakat rule variants, including deterministic table-row comparison, model/hardware metadata recording, and an opt-in nightly/manual GitHub workflow `finance-eval.yml`; recorded non-production baseline/comparison results in `docs/FINANCE_EVALUATION_RESULTS.md` and `benchmarks/finance/results/`).
- Dashboard UI: task-kind JSON examples, model availability/context/alias columns, run-row keyboard selection, toast feedback, timestamped image downloads, optional thinking toggle in the streaming playground, and automatic page refresh on navigation.
- Per-provider `max_batch_size` embedding batch limit (documented for the accelerated ONNX route).

- Audio passthrough capabilities: `audio_speech` and `audio_transcription` provider routes plus OpenAI-compatible `POST /v1/audio/speech`, `POST /v1/audio/transcriptions` and `GET /v1/inference/audio-status`. Requests are scheduler-admitted and run-accounted like image passthrough. Optional `tts-server` (Piper/espeak) and `whisper-server` (whisper.cpp) engines live under `modules/` behind the Compose `audio` profile; FFmpeg video composition stays in consuming media services.
- Multi-engine i7-14700 profile (`.env.i7-14700.example`, `docker-compose.i7-14700.example.yml`) and additive engine options: `llama-coder-server` (Qwen3-Coder-30B-A3B), `llama-qwen4-server` (Qwen4-35B-A3B, lazy mmap + Engram-offload + draft MTP, profile `qwen4`), and `llama-ik-server` (`ik_llamacpp` provider/backend, profile `ik`) for A/B benchmarking. Older llama.cpp/ollama/vLLM/SGLang provider paths remain supported.
- Reproducible engine benchmark tooling (`scripts/bench_engines.py`) and measured host report (`docs/ENGINE_BENCHMARKS_i7-14700.md`) comparing mainline llama.cpp vs ik_llama.cpp on i7-14700 (no AVX-512); vLLM/SGLang documented as not viable for CPU GGUF serving on this host.

### Fixed

- Route-aware context admission now uses the selected route's real context window (not the global default), clamps effective `max_tokens` to the post-prompt budget, and compacts orphan tool results; prevents 32k-route overloads and prompt/token over-admission.
- Sweeper only force-cancels duplicate/stale leases when slot identity matches (or lease is missing), preventing a duplicate request id from cancelling a healthy active stream.
- Structured-output streaming repair now runs even when `include_usage` is enabled, and OpenAI-compatible local_only/hosted_only policy is propagated through chat/stream fallback selection.
- Frontier structured-output `$ref` resolution resolves against the schema root (not nested subschemas) and reports unresolved refs instead of failing open; exclusiveMinimum/exclusiveMaximum accept boolean JSON-schema values.
- Shared budget reserve/settle and tenant token counters are atomic across processes (SQLite), preventing cross-worker budget races; `runs.py` guards non-int token totals.
- API key config fails closed for missing `INFERENCE_API_KEY_FILE` and rejects placeholder keys; admin-key checks use the configured shared key. Lightweight compose uses an 8k-safe provider config to avoid startup crash when `MAX_CONTEXT_LENGTH=8192`.
- Connect/pool/read-header upstream timeout classes are treated as pre-generation and can fall back safely; llama/OpenAI backend stream parsing and error mapping hardened (SSE/data: handling, empty-think filter flush, OpenAI `num_ctx` omitted).
- CI build workflows: PR gateway/llama/sd images are built/verified (not skipped), gateway/llama builds no longer race release `:latest` tag publishing.

### Changed

- The always-on small engine now serves **Qwen3-8B** (Q4_K_M) instead of Qwen3.5-4B: it scored best in the newsroom review/planning benchmark (1.0/1.0 accuracy vs 0.667/0.75, 11.6 s vs 26.8 s average review latency) and keeps the same role aliases (`default`/`automation`). Context is its native 32768 tokens (was 131072 on the 4B); the coding MoE engine is unchanged.

### Fixed

- System stats no longer blocks a threadpool worker for 100ms per poll (`psutil.cpu_percent` uses the non-blocking delta), caches GPU `nvidia-smi` probes separately (5s) to avoid repeated subprocess calls, and reuses provider slot data for the legacy context view to avoid duplicate `/slots` fetches. System stats now report service version, uptime, PID, and process thread count for dashboard visibility.
- Chat routing policy enforcement now rejects `hosted_only` requests that resolve to local providers (matching the existing `local_only` guard) using the shared provider-type classification.
- Task execution bounds in-memory retention of terminal jobs/inputs to prevent unbounded process memory growth over long uptimes.
- Streaming chat: initialize the upstream stream handle before the try/finally so a stream-setup failure cannot mask the real error with an `UnboundLocalError` during cleanup.
- Dashboard/UI: added Runtime & routing visibility (service version/uptime, queue/slots, engine readiness, admission memory, model roles, workload defaults), provider last-error column, and request mix (kind/source) breakdown; `/v1/inference/status` now includes service version metadata.

- Base `docker-compose.yml` now mounts the provider config and sets `INFERENCE_PROVIDERS_CONFIG`, so a plain `docker compose up -d` deploys the multi-provider topology instead of silently starting the gateway in single-provider mode (previously only the overlay files did this). The deployment layout guard now recognizes `_optional_path` env reads.

- Readiness no longer marks passthrough image-generation routes unavailable from the backend model catalog: sd-server advertises a placeholder id (`sd-cpp-local`) instead of the gateway route name (`sdxl-turbo`), so `/ready` permanently reported `unavailable_models: ["sdxl-turbo"]` and `degraded: true` while image generation worked. Image routes now use provider health; `/v1/models` mirrors that for the `available` flag.

- `GET /v1/models` entries now include an `available` flag derived from the live provider model state (route upstream model, or one of its fallbacks, reported installed by `ModelManager`), so discovery clients can tell which advertised models are currently unavailable without cross-calling `/ready`.
- `sd-server` binding/host access: `sd-server` was bound to host loopback `127.0.0.1`, which prevented same-host containers (resolving `host.docker.internal`) from reaching it; deployment configs now bind/publish it appropriately for the intended network path.
- sd provider no longer permanently `unhealthy`: sd-server's CORS origin check (Host-based) rejected the gateway's `sd-server:8080` host with 403, and stable-diffusion.cpp has no `/health` route (404) for the llamacpp health probe. `sd-server` compose now allows `http://sd-server:8080` in `SD_CORS_ORIGINS`, the llamacpp backend health check falls back to `/v1/models` on a `/health` 404, and the sd provider example/live configs carry `api_key_env: SD_SERVER_API_KEY` so probes authenticate.
- Streaming requests no longer fail with `MODEL_TIMEOUT` ("No upstream streaming chunk received for 600.0s") when CPU prefill / first-token latency exceeds the per-chunk idle timeout: the first-chunk wait now uses the chat timeout budget (matching the non-streaming path), while mid-stream idle stall detection keeps the stream timeout. The stale-slot sweeper applies the same TTFT allowance to streams that have emitted no chunk yet.

### Changed

- The coding engine now serves **Mellum 2.1 Thinking** (12B MoE, ~2.5B active, Q4_K_M) instead of Qwen3-Coder-30B-A3B: on the 6-task coding suite (hidden tests) it scored 5/6 vs 3/6 at 21.2 vs 17.1 tok/s, and it is 4.5x faster than gpt-oss-20b which tied its score. The `coding` alias is unchanged for consumers.

### Changed

- Coding engine context raised to the model's native **262,144** (`LLAMA_CTX_SIZE`, gateway `MAX_CONTEXT_LENGTH`, providers `context_length`): Qwen3-Coder-30B-A3B native context is 262144; KV is ~24KB/token at q8_0 (4 KV heads), so doubling adds ~3.2GB — moe `mem_limit` raised 44g → 48g for headroom. Halves compaction frequency in long OpenCode sessions (trigger ~111k → ~222k). Automation engine unchanged at 131072.

### Fixed

- CI container-build step referenced the removed `llama-server` service (retired in the two-engine topology), failing every main-branch push since PR #117 while PR jobs stayed green (step is push-only). Now builds `llama-small-server` and `llama-moe-server`.

### Changed

- Coding role now resolves to **Qwen3-Coder-30B-A3B-Instruct** (Q4_K_M) instead of Qwen3-Coder-Next IQ3_M. Solo benchmark on this host across six candidates (hard-code bench + tool-use + 16k-context probe): Qwen3-Coder-30B scored 3/3 at 17-20 tok/s (fastest), correct tool call with zero narration, 58 tok/s long-context prefill, and its 18.6G weights stay fully resident (23.6G container) — unlike Coder-Next, whose streamed experts collapsed decode to 1.8 tok/s in long live sessions. GLM-4.7-Flash scored 2/3 with slow prefill; Qwen4-35B and general Qwen3-30B-A3B also 3/3-class but streamed/think-tagged. Coder-Next GGUF retained on disk for rollback. Consumers unaffected (they reference the `coding` role).

### Changed

- llama.cpp bumped `b13146` → `b13171` (latest continuous build). All engine images rebuilt and redeployed; verified live (alias chats, tool calls, gateway `/ready`). Note: Qwen3.8-Flash-Next (qwen4exp PLE variant) still fails to load on b13171 (`ple_key` tensor shape) and needs a newer-than-release build; not deployed.

### Changed

- Coding role now resolves to **Qwen3-Coder-Next** (IQ3_M) instead of Nemotron-3.5-Lightning-30B-A3B: purpose-trained for coding agents (80B-A3B hybrid MoE, 3B active/token, 256K native context). Solo benchmark on this host: hard-code bench 3/3 (same as Nemotron) with more token-efficient code (134 vs 188 tokens on the parse_duration fix) and clean tool-call discipline (correct tool call, zero narration chars), at lower raw speed (9-12 vs 14-19 tok/s). Accuracy and token economy prioritized over decode speed. Nemotron GGUF remains on disk for rollback (repoint the `coding` alias + moe LLAMA_MODEL). Prompt-cache RAM 8192 MiB (hybrid KV is far cheaper per token; stays within the 44g limit alongside streamed weights). Consumers unaffected: they reference the `coding` role.

### Changed

- Coding (MoE) engine sampling default is temperature 0.2; adaptive engine reasoning was evaluated and rejected (even budgeted at 1024 thinking tokens it overthinks trivial prompts into empty answers at ~10x latency — deliberation discipline belongs in client harnesses: compaction + verify-before-claim instructions). Reasoning stays off on both engines. Prompt-cache RAM enabled (8192 MiB coding / 8192 MiB small; MoE mem_limit 44g) so multi-turn sessions reuse prefill instead of reprocessing the transcript every turn (measured 4x warm-prefix latency reduction).

### Changed

- Default local chat model is now `qwen3.5-4b` on `llama-small-server` (128K context, reasoning off); `qwen3.5-9b` is no longer a deployed engine (GGUF kept on disk for manual swap-in). Clients must request `qwen3.5-4b` (automation) or `nemotron-30b-a3b` (coding, profile `moe`) explicitly. In providers mode `EMBEDDING_MODEL` remains `nomic-embed-text`.

### Added

- `docker-compose.forge-network.yml` attaches only the authenticated gateway to a shared `jarvis-ai` Docker network for pod-to-pod Forge consumers; the unauthenticated llama-server stays on the project network. README links the end-to-end personal-use guide.
- Gateway-owned role aliases (`default`/`automation` → `qwen3.5-4b`, `coding` → `nemotron-30b-a3b`, `embeddings` → `nomic-embed-text`, `image` → `sdxl-turbo`) in `providers.yaml`, validated at load and advertised in `/v1/models`; consumers reference roles so engine swaps are gateway-only changes.
- Two-engine chat topology: always-on small engine (`llama-small-server`, `qwen3.5-4b` Q4_K_M, reasoning off) for automation workloads such as Newsroom rewrites and image-prompt planning, queue-isolated from coding traffic; the profile-gated `llama-moe-server` (Nemotron-30B-A3B) is the single on-demand coding model. The former default `llama-server` (9B) service is removed and `config/providers.yaml` `local` provider now routes to the small engine. Benchmarked on this host: 4B passes Newsroom planner/translation checks at much lower latency than 9B; Nemotron beats Qwen4-35B-A3B on coding tok/s (14–19 vs 11–13 solo) at half the RAM — Qwen4-35B-A3B (downloaded, loads on b13146+) remains a swap-in candidate, not a deployed service.
- llama.cpp bumped `b12671` → `b13146` (adds Qwen4 tokenizer/architecture support; b12671 fails to load Qwen4 GGUFs with `unknown pre-tokenizer type: 'qwen4'`).

## 0.9.0

### Added

- Live dashboard (`/ui`) improvements: providers panel (health/circuit/active/concurrency/models), streaming playground with Stop + TTFT/usage readout + copy output, model datalist from `/v1/models`, recent-runs model/status filters, and `observability/prometheus-alerts.yml` (queue timeouts/depth, stale sweeps, provider health/circuit, backend errors, active-request age, container memory, scrape-down).

### Changed

- Dashboard fetches now run in parallel with per-panel errors (no silent stale data), sections re-render only when their data changes (no flicker/scroll loss at 2 s polling), and the API key defaults to session storage (local storage only on explicit "remember", with a Sign out clear action).
- Gateway bind/publish address is env-driven (`INFERENCE_BIND_ADDRESS`/`INFERENCE_PORT` actually honored by the container CMD; compose `INFERENCE_BIND_HOST`, default `0.0.0.0:8080` so LAN peer-VM access keeps working).
- Rate limiting enabled by default in compose (300 requests / 60 s); body-limit and rate-limit middlewares now also cover `/sdapi/v1/*`.

### Fixed

- Startup validation rejects unbounded/invalid admission config (`MAX_QUEUE_SIZE=0` previously meant an unbounded queue; non-positive concurrency/body/timeouts now fail fast).
- Per-tenant rolling token-event deques capped; sd-server proxy reuses a process-wide keep-alive HTTP client instead of a new client per call.

## 0.8.0

### Changed

- Default local model is now `qwen3-30b-a3b-q6`, served from `~/models/qwen3-benchmark/Qwen3-30B-A3B-Q6_K.gguf` (container path `/models/qwen3-benchmark/Qwen3-30B-A3B-Q6_K.gguf`) with a 262144-token context enabled by YaRN scaling.
- Tracked defaults, the workstation example, Compose engine settings, provider example, manifest digest, docs and tests now match the new default. Native managed mode accepts explicit RoPE scaling and pooling settings so a trained window can be extended safely. The separate 16 GiB constrained-homelab example intentionally keeps its small Ollama models.
- Chat and embeddings are now served by the same default GGUF by enabling `--embedding --pooling mean`; embedding readiness and preflight no longer depend on a second model.
- Added an opt-in dedicated embedding profile (`config/providers.nomic-embeddings.example.yaml` plus `docker-compose.nomic-embeddings.yml`) for higher retrieval volume. The shared-model default is unchanged.
- `scripts/benchmark.sh` now supports `CONCURRENCY` and reports p95 TTFT, wall time and aggregate output tokens/s. Benchmark evidence confirmed the 8-thread/1-slot defaults: 12-thread and 2-slot candidates regressed both latency and throughput.

### Fixed

- Qwen3's chat template emits an empty `<think></think>` wrapper when thinking is disabled. The gateway now strips only that empty wrapper from chat and streamed responses, including wrappers split across SSE chunks; real reasoning output is preserved.

## 0.7.0

### Changed

- Artifact hygiene: temporary validation/soak evidence is retained for 3 days and SBOMs/release handoff artifacts for 7 days; PR runs and duplicate matrix jobs no longer upload test reports, stale artifacts were purged, and release handoffs upload only distribution files/checksums rather than whole build trees. Uploads remain best-effort so artifact quota cannot fail CI. Immutable release assets stay on GitHub Releases.

### Added

- Provider capability normalization: `providers.yaml` may declare canonical capabilities (`chat`, `streaming`, `embeddings`, `tools`, `structured_output`, `vision`) or provider-specific aliases such as `function_calling`, `json_mode` and `image`. Aliases are normalized before routing, fallback compatibility checks and `/v1/capabilities` advertisement, so all clients see one vocabulary.
- Protocol v1 groundwork: inference protocol header/correlation/request-id propagation on key endpoints, capability response enriched with protocol metadata, and alignment with Core 0.20.0 protocol primitives.
- Cross-repo conformance suite asserting inference protocol headers, versions, and negotiation against canonical Core v1 contracts.
- `/v1/chat/completions` now echoes a safe caller-supplied `X-Correlation-ID` on successful, streaming, and error responses, and includes it in error envelopes for end-to-end trace correlation.
- Consumer attribution: `X-Jarvis-Tenant-ID` / `X-Jarvis-Actor-ID` are sanitized (control chars stripped, length-capped) and echoed on chat, embeddings, models, capabilities, and error responses. A bounded `inference_attributed_requests_total{scope}` metric and a redacted access log line record attribution without creating high-cardinality tenant labels.
- HTTP-level provider-outage/failover acceptance tests: connection failures on the primary route transparently replay on a healthy fallback while preserving trace/attribution headers and never leaking upstream credentials or public model ids; open circuits skip the failed provider; non-retryable 4xx responses and total outages fail closed with an error envelope.
- Validated W3C `traceparent` headers are echoed on chat, streaming, embeddings and error responses, completing the AI Stack -> gateway leg of cross-service trace stitching; malformed or injected values are dropped.
- Native Anthropic Messages and Gemini `generateContent` provider adapters (no extra SDK dependencies): OpenAI-shaped chat, tool calls, catalogs and SSE streams are translated at the provider boundary; credentials stay in `x-api-key`/`x-goog-api-key` headers and are redacted from errors. Select with `type: anthropic` or `type: gemini` in `providers.yaml` (env/secret-file keys only).

## 0.6.1

### Changed

- Shared service primitives (env parsing, bearer auth, request-id validation,
  constant-time credential comparison, secret redaction and OpenAI-compatible
  error envelopes) now come from `jarvis-agent-core==0.20.0`. The gateway owns
  model scheduling, backend routing and supervision.
- Pinned `jarvis-agent-core==0.20.0` and aligned deployment-layout tests with
  the current bind-address default.

### Added

- Optional typed multi-provider gateway configuration (`INFERENCE_PROVIDERS_CONFIG`), with a
  documented YAML schema, a read-only Compose mount, local llama.cpp + remote examples, and a
  container-startup smoke test.
- Per-provider `required` policy: optional providers report degraded health without making
  `/ready` fail, while required routes stay usable through capability-compatible fallbacks.
- `connect_timeout_seconds` for Ollama, llama.cpp, and OpenAI-compatible providers, and all
  configured model routes (including embedding-only models) in `/v1/models`.

### Changed

- Fresh installs keep legacy single-backend mode by default. Operators who want typed providers
  must copy `config/providers.example.yaml`, set `INFERENCE_PROVIDERS_CONFIG_HOST`, and use
  `docker-compose.providers.yml`; credentials remain outside the YAML document.

### Fixed

- Fallback validation now rejects chat fallbacks to models that do not advertise `chat`, and
  runtime chat resolution rejects embedding-only models.
- Upstream HTTP errors from Ollama and llama.cpp are redacted before reaching clients.
- The Ollama Compose healthcheck uses shell semantics so a failed probe is detected correctly.
- Provider YAML permissions are documented as `0644` and verified from the container application
  user, so host-owned `0600` config files cannot break startup.

### Tests

- Added a mocked OpenAI-compatible gateway integration test that drives chat and embeddings through
  the real registry, scheduler, HTTP API, and backend with a mock upstream transport.
- Added API-level readiness tests that contrast degraded optional routes (HTTP 200) with required
  routes missing their upstream model (HTTP 503).

## 0.6.0 - 2026-11-24

### Added

- Optional native `llama-server` supervision with ownership/PID reporting, health gating, bounded
  restart recovery, graceful shutdown, live log rotation, and version-probed optional flags.
- GGUF metadata inspection, complete split-shard discovery, explicit model maps, model lifecycle
  endpoints, runtime capabilities, context/output admission, and estimated weights-plus-KV memory
  checks for managed local runtimes.
- Workstation and constrained homelab environment profiles. Existing Ollama defaults remain in
  place.
- Qwen3-Next hybrid attention/recurrent memory estimation, component-level managed-runtime
  admission diagnostics, tokenizer-backed llama.cpp chat context checks, and startup/shutdown race
  protection for the owned process group.
- Containerized `llama-server` image with the official llama.cpp release binary installed at build
  time. No host binary or shared-library mounts are required; only `./models` is mounted read-only.
- Deterministic GGUF selection with `LLAMA_MODEL`, model aliasing with `LLAMA_ALIAS`, and a startup
  loop that waits for a mounted model instead of entering a restart loop.
- Documented containerized model switching: restart `llama-server` to load a different GGUF; the
  gateway refreshes the catalog automatically when the alias is unchanged.

### Changed

- Managed llama.cpp now passes the engine-parity flags that other OpenAI-compatible servers rely
  on: `--jinja` for the model chat template (tool calls, roles, reasoning extraction), `--metrics`
  for engine-level telemetry, plus opt-in `--mlock`, `--n-gpu-layers`, `--cache-reuse` and
  `--reasoning-format`. Every flag is still gated on the `--help` capability probe.
- CPU thread defaults follow the physical core count instead of a fixed `8`, avoiding SMT
  oversubscription on small hosts.
- `LLAMACPP_STARTUP_TIMEOUT_SECONDS` defaults to `300` so large GGUFs can finish loading.
- Startup logs warn about configurations that degrade throughput or safety: gateway concurrency
  above `LLAMACPP_PARALLEL`, unused llama.cpp slots, quantized KV caches without flash attention,
  non-loopback managed binds, and `LLAMACPP_JINJA=false`.
- Empty numeric environment values now fall back to defaults instead of raising at import time.
- The default Compose stack now runs llama.cpp as the primary engine in a dedicated container. The
  gateway connects over `LLAMACPP_URL` and overrides managed mode to `false`; native managed mode
  remains available for workstation deployments.
- The gateway image installs its pinned Python dependencies and starts through `uvicorn`, so the
  Compose build is self-contained.
- The installer, environment example, README and runbook now describe the llama.cpp container
  workflow, including how to change the mounted model.
- Release metadata (version, changelog top entry, README status line and workflow Dockerfile path) is
  now checked by `scripts/check_release_consistency.py` in both CI and release gates. The stale PyPI
  badge was removed and links now use the canonical `Akr-Byte` repository.
- Tag-triggered releases are idempotent and support a manual retry, validate distributions with
  `twine`, verify the wheel in a clean environment, attach `SHA256SUMS`, publish lowercase GHCR tags
  including `latest`, and scan the image at `HIGH,CRITICAL` to match the security workflow.
- `docs/releasing.md` documents the version policy, pre-release checklist, local CI-equivalent gate,
  publication steps and post-release verification.
- The gateway image installs the patched `zlib1g` build and drops pip/ensurepip after dependency
  installation. This clears the `HIGH` Trivy findings from the pinned base's stale `zlib1g` and
  from pip's vendored SBOM (stale `msgpack`, `setuptools` and `urllib3` copies that are never used
  at runtime), without suppressing any advisory.
- The release workflow refuses to publish a tag whose commit is not an ancestor of `origin/main`,
  so a tag pushed from an unmerged feature branch can no longer produce a release.
- The `llama-server` bind mount now follows `MODEL_DIRECTORY`, so GGUF files can live in the OS home
  directory (`~/models`) or any absolute host path instead of the repository checkout. The installer
  expands `~` the same way and all model-switching docs use the configured host directory. The
  installer now discovers GGUFs one directory deep, matching the engine entrypoint's split-shard
  folders. `.env.example` and the configuration table now document `LLAMA_MODEL` separately from the
  native-mode `LLAMACPP_MODEL`, since the containerized engine needs an in-container path. Added a
  note that client output limits must not exceed `MAX_OUTPUT_TOKENS`.

### Performance

- Optional speculative decoding: `LLAMACPP_DRAFT_MODEL` (draft GGUF path) now maps to the
  llama-server `--draft-model` flag when the installed build advertises it, enabling the
  draft-then-verify loop that is the largest CPU-only throughput lever for local serving.
- Optional speculative-decoding sampling bounds: `LLAMACPP_DRAFT_MAX_LEN` (draft token horizon,
  default 5) and `LLAMACPP_DRAFT_MIN_LEN` (minimum draft length before verification starts, default
  5) map to llama-server `--draft-max-len` / `--draft-min-len` when a draft model is configured.
- Optional speculative-decoding draft context size: `LLAMACPP_DRAFT_CTX_SIZE` (default 0 = engine
  default) maps to `--draft-ctx-size` when a draft model is configured and the flag is supported.
- Exact tokenizer-based context admission only runs near the context limit (>= 80% of prompt plus
  output budget); shorter prompts skip the extra engine round-trip before generation.
- Streaming requests always ask llama.cpp for a terminal usage chunk so completion tokens are
  metered, and the usage-only chunk is filtered out for clients that did not request it.
- GGUF discovery caches parsed headers by path, size and mtime and skips materialising tokenizer
  vocabulary arrays, so `/v1/model-registry`, `/v1/models/{id}` and status endpoints no longer
  re-parse every model on each call (a 150k-token vocabulary costs ~20 ms per scan).
- `inference_active_model` is counted per model, so it stays correct when
  `MAX_CONCURRENT_REQUESTS > 1`.
- The body-limit middleware is pure ASGI: no per-request wrapper task, and streaming responses
  keep their disconnect semantics.
- llama.cpp HTTP connection limits scale with gateway concurrency instead of a fixed pool of two.
- The containerized llama-server now receives the full `LLAMACPP_*` tuning set from `.env`. The
  entrypoint capability-probes renamed flags, sizes context as
  `MAX_CONTEXT_LENGTH * LLAMACPP_PARALLEL`, enables flash attention for quantized KV caches, and
  supports speculative decoding on both current `--spec-draft-*` and legacy `--draft-*` builds.
- Thread defaults are clamped by cgroup CPU quota and process affinity, avoiding SMT oversubscription
  inside resource-limited containers.
- Oversized multi-message chats are compacted once by dropping the oldest non-system messages and
  the compacted payload is actually forwarded to the engine; the previous implementation discarded
  its trimmed copy and re-estimated every suffix.
- llama.cpp model-state refreshes reuse the `/v1/models` response instead of issuing a second
  identical request for `loaded_models()`.
- Stale stream slots are reclaimed at 1.1x the configured timeout with a 5-30s sweep, instead of
  1.5x with a 150s sweep that could stall the only slot for minutes.
- `scripts/benchmark.sh` reads `DEFAULT_MODEL` from `.env` and reports time to first token and
  decode tokens/s in addition to total latency.
- SSE lines are decoded once by the scheduler and the parsed event is attached to the streamed line,
  so the API layer no longer re-parses every token to decide whether to suppress a usage chunk.
- The containerized engine now receives explicit `--threads` / `--threads-batch` values matching its
  Compose CPU quota, instead of inheriting host-core defaults that oversubscribe the container.
- Model-discovery results are cached for two seconds, removing repeated `rglob` and `stat` work from
  status and metadata endpoints while still noticing model changes.

### Fixed

- Managed model load pre-flights the target GGUF and returns `409 MODEL_FILE_MISSING` without
  unloading the running model, instead of stopping the working model before discovering that the
  new profile path is missing.
- Gateway concurrency above `LLAMACPP_PARALLEL` is logged at startup; those requests previously
  queued inside `llama-server` and surfaced as gateway timeouts rather than a clear `429`.
- `llama-server` healthchecks use `CMD-SHELL`, and the entrypoint passes an explicit `--port 8080`
  and the configured model alias, so Compose dependency gating and gateway model discovery work
  reliably.
- `MAX_CONTEXT_LENGTH` now defaults to the documented 16384 tokens in code and environment examples;
  llama-server receives an explicit `--ctx-size` matching the gateway admission limit.
- `Settings.active_backend` now reports `ollama` when no llama.cpp URL or managed child is configured
  instead of always reporting `llama.cpp`.
- GGUF selection is sorted and warns when multiple models are mounted; the engine port is published
  on loopback and the engine container has CPU, memory and PID limits.
- `LLAMACPP_CACHE_RAM_MIB` is passed to `llama-server --cache-ram` in MiB rather than bytes, matching
  the engine's documented unit.
- Speculative-decoding sampling flags are only forwarded when `LLAMACPP_DRAFT_MODEL` is set, so a
  target-only engine never receives draft parameters.
- The installer waits up to six minutes for `llama-server` health, matching the extended Compose
  startup window for large GGUF loads.
- Managed `--cache-ram` now receives MiB rather than bytes, matching the pinned llama.cpp build, and
  zero is forwarded explicitly so the engine's 8192 MiB default cannot silently apply.
- A compacted prompt that was rejected by the exact tokenizer is re-counted with the same tokenizer
  before being accepted; a heuristic can no longer re-admit a prompt the engine rejected.
- Stale-stream cleanup cancels the task driving the abandoned backend stream and marks the lease
  released, preventing a late cleanup from decrementing another live request's model gauge.
- Engine capability probing matches whole option tokens, so a longer or deprecated flag in the help
  text can no longer be mistaken for support.
- The benchmark's decode-rate metric excludes the first token, whose generation time is already
  counted in time to first token.
- Enabling `LLAMACPP_EMBEDDINGS` with an external engine now logs a warning that `--embedding` must
  be supplied through `LLAMA_EXTRA_ARGS`; the thread-oversubscription warning is limited to managed
  mode, where gateway affinity actually describes the engine process.
- All three images now declare a non-root `USER`, clearing Trivy `DS-0002` in the security workflow;
  the gateway, engine and Ollama containers were verified to start and serve as `appuser`.
- The release workflow builds the root `Dockerfile` instead of the deleted `docker/Dockerfile`, so
  tag-triggered image publishing works with the modular image layout.
- Ruff no longer flags the forward reference in the discovery cache annotation, and the formatter
  check passes across the tree.

## 0.5.1

### Fixed

- **GW-15 wiring**: the scheduler now passes `trial_timeout` to every circuit
  breaker and calls `abandon_trial()` when an admitted half-open trial exits
  without a verdict (cancellation, client disconnect, or a pre-backend
  admission failure). Previously the trial-wedge protection existed in
  `CircuitBreaker` but was never enabled, so a half-open trial that exited
  without reporting success/failure could reject every caller forever.
- **GW-21 llama.cpp streaming**: OpenAI-format streams from llama.cpp end with
  the `data: [DONE]` sentinel rather than Ollama's `done` event. The scheduler
  now treats `[DONE]` (and an OpenAI `usage` chunk) as the terminal event
  instead of failing every llama.cpp stream with `502 STREAM_INCOMPLETE`, and
  token metrics are recorded from the OpenAI usage chunk. The gateway no
  longer appends a duplicate `[DONE]` when the backend already sent one.
- **GW-5 chunked bodies**: `POST /v1/*` requests using
  `Transfer-Encoding: chunked` without a `content-length` are rejected with
  `411 LENGTH_REQUIRED` instead of bypassing the request-size cap.
- **GW-13 request ids**: client-supplied `X-Request-ID` values are only echoed
  when they are at most 128 header-safe characters; otherwise a generated id
  is used. The previous behavior echoed arbitrary/unbounded values into
  response headers and payload `id` fields.
- **GW-11 tool_choice honesty**: `tool_choice=none` is now enforced by
  stripping the tools; other values are tolerated but explicitly advertised as
  unenforced via `/v1/capabilities.limitations`.
- Embeddings responses report an estimated `usage.prompt_tokens` instead of a
  misleading zero.
- `LlamaCppBackend.available_models()` degrades to an empty catalog on
  transport errors instead of leaking a raw `httpx` exception through the
  readiness path.

## 0.5.0

### Breaking / wire-contract changes

- InferenceError responses now return the OpenAI error envelope
  (`{"error": {"code", "message", "retryable", "request_id"}}`) instead of
  FastAPI's `{"detail": ...}` shape, so OpenAI-SDK clients get native error
  handling across non-streaming and streaming paths.
- Previously tolerated-but-unimplemented chat parameters (`n`, `logprobs`,
  `top_logprobs`, `logit_bias`, `presence_penalty`, `frequency_penalty`) are
  now rejected with an OpenAI-format `400 UNSUPPORTED_PARAMETER` instead of
  being silently dropped.
- A backend stream that ends without its terminal `done` event now fails with
  `502 STREAM_INCOMPLETE` (retryable) instead of being counted as a success.
- `POST /v1/*` request bodies larger than `MAX_REQUEST_BODY_MIB` (default 8)
  are rejected with `413 REQUEST_TOO_LARGE` before validation.
- Prompts that do not fit the effective context window are rejected with
  `400 CONTEXT_LIMIT_EXCEEDED` at admission instead of being silently
  truncated by the backend with HTTP 200.

### Streaming compliance

- Malformed backend SSE lines are skipped and logged instead of aborting an
  otherwise healthy stream.
- Ollama's `done_reason` is mapped exactly like the non-streaming path, so
  tool calls finish as `finish_reason: "tool_calls"` in streaming too.
- Streaming tool calls are emitted as OpenAI-indexed deltas
  (`{index, id, type, function:{name, arguments}}`) so OpenAI-SDK stream
  parsers work.
- `stream_options.include_usage` is honored with a final usage-only chunk
  (empty choices); without it the usage object stays inline on the final
  chunk.

### Ops / reliability

- `MAX_QUEUE_SIZE=0` is clamped to 1 (`asyncio.Queue` treats maxsize=0 as
  unbounded), restoring the bounded-queue guarantee.
- uvicorn starts with `--timeout-graceful-shutdown 25` (under the Compose
  30s `stop_grace_period`) so in-flight generations finish or fail cleanly
  instead of being killed mid-stream.
- The ollama container now receives the recorded `OLLAMA_NUM_THREADS` /
  `OLLAMA_KV_CACHE_TYPE` operator knobs.
- Compose and Dockerfile healthchecks probe `/ready` (backend-aware) instead
  of `/health`.
- Falsy `keep_alive` (0 = unload immediately) no longer falls back to the
  configured residency default; the `think` flag is only sent to
  thinking-capable model families.
- `ACTIVE_REQUEST_AGE` tracks the oldest active entry instead of being
  stomped to zero on every admission.
- The OpenAPI version metadata now tracks the installed package version
  instead of a hardcoded constant.

## 0.4.0

### Features

- First-class reasoning-model support: `/v1/chat/completions` accepts a `think` parameter (`true`/`false`). Qwen3-family models are forced to explicit non-thinking mode by default (`OLLAMA_DEFAULT_THINK`, default `false`) so callers no longer silently burn the token budget on reasoning.
- Reasoning output is surfaced OpenAI-style as `reasoning_content` in both non-streaming messages and streaming deltas when thinking is enabled, instead of empty content blocks.

### Ops notes

- Optimized CPU profile on modern hosts: measured ~26 tok/s on `qwen3:4b` and ~14 tok/s on `qwen3:8b` with `OLLAMA_NUM_THREADS=8` on an i7-14700; thread counts beyond 8 collapse restartless throughput because decode is memory-bandwidth bound.
- Model registry now provisioned with `qwen3:8b`; recorded in `models/manifest.yaml`.

## 0.3.3

### Reliability

- Acquire the bounded inference slot before refreshing backend model state, preventing concurrent queued requests from duplicating model-state checks; release the slot even if preparation fails.
- Count only waiting requests in queue depth/capacity; the active inference slot is reported separately.
- Reuse cached model discovery during readiness probes instead of forcing redundant backend calls, and align OpenAPI version metadata with package version 0.3.3.
- Honor `MAX_LOADED_MODELS` in Compose while preserving the safe default of one model; this enables measured two-model residency experiments without changing default memory behavior.
- Bound per-request context overrides and embedding batch size before queue admission to protect CPU-only hosts from oversized requests.
- Include timed-out requests in queue-wait latency histograms so observed wait distributions are not biased toward successful admissions.
- Increase the default queue wait to 90 seconds to match realistic CPU-only generation latency while retaining bounded queue size and single-request concurrency.
- Return `Retry-After` guidance for explicit queue-full and queue-timeout rejections, including streaming requests before SSE headers are committed.

### Tests

- Cover serialized model preparation and queue/slot cleanup after a waiting request times out.


## 0.3.2

### Performance and reliability

- Batch embedding inputs into one Ollama `/api/embed` request, preserving input order and rejecting incomplete batches.
- Return immediately for an empty embedding batch without waking the backend.

### Tests

- Cover batching, response ordering, empty input, and incomplete backend responses.


## 0.3.1

### Security

- Fail startup when `INFERENCE_API_KEY` is missing unless the explicit development-only `INFERENCE_ALLOW_INSECURE_NO_AUTH=true` override is set.
- Return 503 when authentication is not configured and 401 when configured credentials are missing or invalid.

### Reliability

- Add regression coverage ensuring ambiguous backend generation timeouts are not automatically replayed.
- Add security configuration and authentication tests.
