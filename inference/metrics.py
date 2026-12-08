from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, generate_latest

from inference.models import model_manager
from inference.resources import status as resource_status

REQUESTS = Counter("inference_requests_total", "Inference requests.", ["model", "status"])
# Bounded attribution label: high-cardinality tenant ids must not become
# Prometheus label values. The exact tenant is available in echoed response
# headers and structured access logs instead.
ATTRIBUTED_REQUESTS = Counter(
    "inference_attributed_requests_total",
    "Requests by consumer attribution scope and source client.",
    ["model", "scope", "source"],
)
LATENCY = Histogram("inference_request_duration_seconds", "Inference request duration.", ["model"])
QUEUE_WAIT = Histogram(
    "inference_queue_wait_seconds",
    "Time spent waiting for an inference slot.",
    ["model"],
)
TTFT = Histogram(
    "inference_time_to_first_token_seconds",
    "Time from backend start to first streamed token.",
    ["model"],
)
GENERATION_DURATION = Histogram(
    "inference_generation_duration_seconds",
    "Backend generation duration in seconds.",
    ["model"],
)
TOKENS = Counter("inference_tokens_total", "Inference tokens.", ["model", "kind"])
TOKENS_PER_SECOND = Histogram(
    "inference_tokens_per_second", "Observed output token generation rate.", ["model"]
)
TOKEN_ESTIMATE_RATIO = Histogram(
    "inference_token_estimate_ratio",
    "Actual prompt tokens divided by the heuristic admission estimate "
    "(>1 means the estimator undercounts).",
    ["model"],
    buckets=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
)
MODEL_LOAD = Histogram("inference_model_load_seconds", "Observed model load duration.", ["model"])
QUEUE = Gauge("inference_queue_depth", "Requests waiting for an inference slot.")
ACTIVE_REQUESTS = Gauge("inference_active_requests", "Currently executing inference requests.")
ACTIVE_REQUEST_AGE = Gauge(
    "inference_active_request_age_seconds",
    "Age of the oldest active inference request.",
)
QUEUE_TIMEOUTS = Counter(
    "inference_queue_timeouts_total",
    "Requests rejected after waiting too long for an inference slot.",
)
CANCELLED_REQUESTS = Counter(
    "inference_cancelled_requests_total",
    "Inference requests cancelled by the caller.",
    ["kind"],
)
RESOURCE_REJECTIONS = Counter(
    "inference_resource_rejections_total", "Resource-pressure rejections."
)
BACKEND_ERRORS = Counter(
    "inference_backend_errors_total",
    "Backend failures and timeouts.",
    ["backend", "code"],
)
STALE_REQUESTS = Counter(
    "inference_stale_requests_total",
    "Abandoned requests whose slots were reclaimed by the sweeper.",
)
CIRCUIT_STATE = Gauge(
    "inference_circuit_open",
    "Whether the backend circuit is open (1) or closed.",
    ["backend"],
)
PROVIDER_REQUESTS = Counter(
    "inference_provider_requests_total",
    "Requests routed to an inference provider.",
    ["provider", "model", "status"],
)
PROVIDER_LATENCY = Histogram(
    "inference_provider_request_duration_seconds",
    "Provider request duration.",
    ["provider", "model"],
)
PROVIDER_ERRORS = Counter(
    "inference_provider_errors_total",
    "Provider failures by stable error code.",
    ["provider", "code"],
)
PROVIDER_CIRCUIT = Gauge(
    "inference_provider_circuit_open",
    "Whether a provider circuit is open (1) or closed.",
    ["provider"],
)
PROVIDER_HEALTH = Gauge(
    "inference_provider_healthy",
    "Last observed provider health (1 healthy, 0 unhealthy).",
    ["provider"],
)
PROVIDER_ACTIVE = Gauge(
    "inference_provider_active_requests",
    "Currently executing requests per provider.",
    ["provider"],
)
PROVIDER_CONCURRENCY_LIMIT = Gauge(
    "inference_provider_concurrency_limit",
    "Configured per-provider concurrency limit (0 means gateway-wide).",
    ["provider"],
)
FALLBACKS = Counter(
    "inference_fallbacks_total",
    "Requests served by an explicitly configured fallback model.",
    ["model", "fallback", "reason"],
)
ACTIVE_MODEL = Gauge("inference_active_model", "Whether the model is active.", ["model"])
MODEL_WARM = Gauge("inference_model_warm", "Whether the model is currently warm.", ["model"])
HOST_MEMORY_AVAILABLE = Gauge(
    "inference_host_memory_available_gib", "Available host memory in GiB."
)
CONTAINER_MEMORY_AVAILABLE = Gauge(
    "inference_container_memory_available_gib",
    "Available inference-container memory in GiB.",
)
ADMISSION_MEMORY_AVAILABLE = Gauge(
    "inference_admission_memory_available_gib",
    "Memory available to model admission in GiB.",
)
MEMORY_BUDGET = Gauge(
    "inference_memory_budget_gib", "Configured model admission memory budget in GiB."
)
CPU_PERCENT = Gauge("inference_host_cpu_percent", "Host CPU utilization percentage.")
RUNTIME_STATE = Gauge("inference_runtime_state", "Managed engine lifecycle state.", ["state"])
RUNTIME_RESTARTS = Counter("inference_runtime_restarts_total", "Managed runtime restarts.")
RUNTIME_MEMORY_ESTIMATE = Gauge(
    "inference_runtime_estimated_memory_gib",
    "Estimated managed runtime memory in GiB; not observed process consumption.",
)
CONTEXT_USAGE = Histogram(
    "inference_context_usage_ratio",
    "Estimated or tokenizer-counted prompt plus output budget / context window.",
    ["model"],
)
_reported_runtime_restarts = 0


def render() -> bytes:
    global _reported_runtime_restarts
    resources = resource_status()
    HOST_MEMORY_AVAILABLE.set(_float(resources.get("host_memory_available_gb")))
    CONTAINER_MEMORY_AVAILABLE.set(_float(resources.get("container_memory_available_gb")))
    ADMISSION_MEMORY_AVAILABLE.set(_float(resources.get("admission_memory_available_gb")))
    MEMORY_BUDGET.set(_float(resources.get("memory_budget_gb")))
    CPU_PERCENT.set(_float(resources.get("cpu_percent")))
    from inference.llamacpp_runtime import RuntimeState, runtime

    runtime_status = runtime.status()
    for state in RuntimeState:
        RUNTIME_STATE.labels(state=state.value).set(
            1 if runtime_status["state"] == state.value else 0
        )
    restart_count_raw = runtime_status.get("restart_count") or 0
    try:
        restart_count = int(str(restart_count_raw))
    except (TypeError, ValueError):
        restart_count = 0
    restart_delta = restart_count - _reported_runtime_restarts
    if restart_delta > 0:
        RUNTIME_RESTARTS.inc(restart_delta)
        _reported_runtime_restarts += restart_delta
    if runtime_status.get("estimated_memory_gib") is not None:
        RUNTIME_MEMORY_ESTIMATE.set(_float(runtime_status.get("estimated_memory_gib")))
    model_state = model_manager.status()
    warm_raw = model_state.get("warm_models") or []
    configured_raw = model_state.get("configured_models") or []
    warm = {str(m) for m in warm_raw} if isinstance(warm_raw, list) else set()
    configured = [str(m) for m in configured_raw] if isinstance(configured_raw, list) else []
    for model in configured:
        MODEL_WARM.labels(model=model).set(1 if model in warm else 0)
    return generate_latest()


def _float(value: object) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float, str, bytes, bytearray)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0
    return 0.0
