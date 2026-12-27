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

Cleanup runs at worker startup and every 100 terminal task saves. When the
SQLite shared store is disabled, task state is process-local and does not survive
restarts; in-memory idempotency entries are also pruned.

## Recovery queue behavior

Startup restores queued jobs only up to the configured bounded queue capacity.
Jobs beyond that capacity are marked failed with TASK_RECOVERY_QUEUE_FULL rather
than remaining queued forever without a worker able to discover them. Clients
can resubmit with a fresh idempotency key after reviewing the failure.

## Multi-worker deployment boundary

SQLite-backed task claiming and quota state are shared across workers, but
hot-path chat scheduler semaphores, provider semaphores, circuit-breaker state,
and active-request gauges remain process-local. Do not increase Uvicorn workers
or run multiple gateway replicas expecting a global inference concurrency limit.
Keep one gateway worker per constrained inference instance until distributed
admission leases are implemented and load-tested.

## Numeric configuration

Provider timeout/recovery values and runtime memory/time limits must be finite
and positive. NaN and infinity are rejected during configuration parsing or
startup rather than reaching timeout and resource-admission code.
