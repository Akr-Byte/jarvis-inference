# Task retention and deployment hardening

## Durable task retention

Terminal task metadata is retained for at most seven days by default, with a hard
cap of 5,000 terminal records. Input payloads are deleted with their terminal
records. Active jobs are never removed by retention cleanup.

Idempotency records have an independent 24-hour default TTL. Reusing an
idempotency key after its TTL may create a new task; clients should retry within
the configured retention window.

| Environment variable | Default | Meaning |
| --- | ---: | --- |
| TASK_RETENTION_SECONDS | 604800 | Maximum age of terminal task records |
| TASK_MAX_TERMINAL_RECORDS | 5000 | Maximum number of terminal task records |
| IDEMPOTENCY_RETENTION_SECONDS | 86400 | Idempotency-key retention period |

Cleanup runs at worker startup, every 100 terminal task saves, and periodically
during quiet periods. Idempotent task submission is persisted transactionally
with the task and its input, preventing duplicate jobs across workers. When the
SQLite shared store is disabled, task state is process-local and does not survive
restarts; in-memory idempotency entries are also pruned.

## Recovery queue behavior

Startup restores queued jobs up to the configured bounded queue capacity.
Additional durable queued jobs remain persisted and are discovered by idle
workers through the shared task-table poller; they are not discarded merely
because one process's local queue is full. Jobs with missing input payloads are
failed with TASK_RECOVERY_INPUT_MISSING.

When a shared store is enabled, idle workers also poll the durable task table.
Task claims happen atomically before waiting for admission, so duplicate queue
entries cannot reserve capacity while waiting to discover that another worker
already owns the task. A worker startup does not fail a task whose heartbeat is
still fresh; abandoned routing/running tasks are marked retryable after the
queue-timeout window plus a safety margin. Unique worker identities allow
running tasks to observe cancellation or stale-recovery decisions made by
another worker. Terminal cleanup uses a transactional finalizer lease, so
only one live worker records the run and attempts callback delivery at a time.
The finalizer retains the input/callback details until both the callback attempt
and durable completion marker have been written. If a worker crashes while
finalizing, another worker retries after the lease expires; because a crash can
occur after a remote callback is accepted but before the completion marker is
committed, callback consumers should deduplicate by task ID. Callback delivery
remains best-effort; terminal tasks awaiting finalization are polled and retried
when shared storage becomes available again.

## Shared admission and modality weighting

Synchronous scheduler requests and standalone multimodal task workers
always share a process-local weighted admission controller. Chat/understanding
requests reserve one unit, image generation/editing reserve two, and video
generation reserves three (clamped to configured capacity). This protects
single-worker deployments even when the shared store is disabled. Standalone
media tasks also acquire the same in-process provider semaphore as scheduler
requests, so provider-specific concurrency limits are not bypassed by image,
video, or audio jobs.

When `INFERENCE_SHARED_STORE` is set to a local SQLite file shared by gateway
workers on the same host, the same requests also acquire transactional
cross-worker admission leases. Leases have expiries and are renewed while work
is active, so a process crash does not permanently consume capacity. If the
variable is configured but the store cannot be opened, admission fails closed
instead of silently falling back. Keep this database on a local filesystem;
SQLite WAL is not a safe coordination primitive for arbitrary network filesystems.

The global capacity is `MAX_CONCURRENT_REQUESTS`. Chat/vision/embedding/OCR and
reranking task adapters acquire through the scheduler exactly once. Image
generation/editing tasks reserve two units; video generation reserves three;
audio tasks reserve one. The reservation is clamped to the configured global
capacity. This is weighted admission, not a prediction of exact RAM/VRAM use.
Batch fan-out is reduced to one concurrent step under high CPU or low memory
headroom, and to half the normal fan-out under moderate pressure.

The authenticated runtime status includes `shared_admission.configured`,
`available`, `global_units_in_use`, and per-provider
`provider_units_in_use`. A configured but unavailable store is surfaced as
unavailable and new admissions fail closed. If a live lease cannot be renewed,
the owning request/task is cancelled rather than continuing without a reservation.

Provider concurrency caps are also coordinated with provider-scoped leases for
scheduler-routed requests and multimodal task workers. Circuit-breaker state,
provider health observations and active-request gauges remain process-local;
a failure observed by one worker does not currently open the circuit in every
other worker. Keep one gateway worker per provider/runtime when shared circuit
state is a hard availability requirement.

## Task callback security

Callback URLs are HTTPS-only. Every DNS answer must be a globally routable IP
address, and delivery connects directly to the validated IP while retaining the
original hostname for TLS SNI and certificate verification. This prevents a
second DNS lookup from rebinding a previously validated public hostname to a
private or loopback address. Redirects are not followed.

## Numeric configuration

Provider timeout/recovery values and runtime memory/time limits must be finite.
Values representing active timeouts/capacities must also be positive; documented
zero sentinels (for example, disabled rate limiting and optional model-memory
estimates) remain valid. NaN and infinity are rejected during configuration
parsing or startup rather than reaching timeout and resource-admission code.
