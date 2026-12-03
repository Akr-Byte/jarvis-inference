from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from jarvis_core.env import env_csv as _csv
from jarvis_core.env import env_float as _float
from jarvis_core.env import env_int as _int

from inference.provider_config import ModelRoute, ProviderDocument, load_provider_document


def _optional_path(name: str) -> Path | None:
    value = os.getenv(name, "").strip()
    return Path(value).expanduser() if value else None


def _physical_cores() -> int:
    """Best-effort physical core count; CPU-heavy defaults should not use SMT siblings."""
    try:
        import psutil

        return max(1, psutil.cpu_count(logical=False) or 8)
    except Exception:  # pragma: no cover - psutil is a hard dependency
        return 8


def _cpu_quota() -> int | None:
    """Return the effective CPU quota when the process is container-limited."""
    try:
        values = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        if len(values) == 2 and values[0] != "max":
            quota, period = int(values[0]), int(values[1])
            if period > 0:
                return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8"))
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8"))
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def _available_cores() -> int:
    """Physical cores bounded by cgroup quota and CPU affinity."""
    cores = _physical_cores()
    quota = _cpu_quota()
    if quota is not None:
        cores = min(cores, quota)
    try:
        cores = min(cores, len(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - non-Linux
        pass
    return max(1, cores)


def _model_id_from_path(value: str) -> str:
    stem = Path(value).expanduser().stem
    return re.sub(r"-\d{5}-of-\d{5}$", "", stem)


def _default_model() -> str:
    configured = os.getenv("DEFAULT_MODEL", "").strip()
    if configured:
        return configured
    mapped = next(
        (
            entry.split("=", 1)[0].strip()
            for entry in os.getenv("LLAMACPP_MODEL_MAP", "").split(";")
            if "=" in entry
        ),
        "",
    )
    if mapped:
        return mapped
    alias = os.getenv("LLAMACPP_ALIAS", "").strip()
    if alias:
        return alias
    model_path = os.getenv("LLAMACPP_MODEL", "").strip()
    return _model_id_from_path(model_path) if model_path else "qwen3.5-9b"


def _embedding_model() -> str:
    """Public embedding model ID; defaults to the served chat model when shared.

    Keep explicit `EMBEDDING_MODEL` for a dedicated embedding engine. Otherwise,
    when the same llama.cpp engine also serves embeddings, reuse `LLAMACPP_ALIAS`
    so model identity has a single source. Pure-Ollama setups keep `nomic-embed-text`.
    """
    configured = os.getenv("EMBEDDING_MODEL", "").strip()
    if configured:
        return configured
    alias = os.getenv("LLAMACPP_ALIAS", "").strip()
    serves_embeddings = os.getenv("LLAMACPP_EMBEDDINGS", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if serves_embeddings and alias:
        return alias
    return "nomic-embed-text"


@dataclass
class Settings:
    host: str = field(default_factory=lambda: os.getenv("INFERENCE_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _int("INFERENCE_PORT", 8080))
    api_key: str = field(
        default_factory=lambda: (
            Path(os.getenv("INFERENCE_API_KEY_FILE", "")).expanduser().read_text().strip()
            if os.getenv("INFERENCE_API_KEY_FILE")
            else os.getenv("INFERENCE_API_KEY", "").strip()
        )
    )
    # Optional in-memory per-key rate limiting (requests per window); 0 disables.
    rate_limit_requests: int = field(default_factory=lambda: max(0, _int("RATE_LIMIT_REQUESTS", 0)))
    rate_limit_window_seconds: float = field(
        default_factory=lambda: max(0.1, _float("RATE_LIMIT_WINDOW_SECONDS", 60.0))
    )
    # Optional CORS allowlist for browser clients; empty disables CORS entirely.
    cors_allow_origins_raw: str = field(
        default_factory=lambda: os.getenv("CORS_ALLOW_ORIGINS", "").strip()
    )
    # Optional per-tenant request quotas: `tenant1=100,tenant2=500` (lifetime
    # request cap per tenant). Empty = no per-tenant quota.
    tenant_request_quotas_raw: str = field(
        default_factory=lambda: os.getenv("INFERENCE_TENANT_REQUEST_QUOTAS", "").strip()
    )
    # Optional per-tenant total-token quotas: `tenant1=10000,tenant2=100000`.
    tenant_token_quotas_raw: str = field(
        default_factory=lambda: os.getenv("INFERENCE_TENANT_TOKEN_QUOTAS", "").strip()
    )
    # Optional admin key for privileged routes (model lifecycle, metrics,
    # provider/runtime introspection). If set, non-admin keys are rejected.
    admin_api_key: str = field(
        default_factory=lambda: os.getenv("INFERENCE_ADMIN_API_KEY", "").strip()
    )
    # Optional per-tenant API keys: `tenant1=key1,tenant2=key2`. A caller
    # presenting a tenant key authenticates AS that tenant; tenant attribution
    # is then verified, not self-asserted. The shared `api_key` (if set) is a
    # separate global/admin key.
    tenant_api_keys_raw: str = field(
        default_factory=lambda: os.getenv("INFERENCE_TENANT_API_KEYS", "").strip()
    )
    allow_insecure_no_auth: bool = field(
        default_factory=lambda: (
            os.getenv("INFERENCE_ALLOW_INSECURE_NO_AUTH", "false").strip().lower()
            in {"1", "true", "yes"}
        )
    )
    max_concurrent_requests: int = field(
        default_factory=lambda: max(1, _int("MAX_CONCURRENT_REQUESTS", 1))
    )
    # asyncio.Queue treats maxsize=0 as "unbounded" (GW-1), so clamp to 1+.
    max_queue_size: int = field(default_factory=lambda: max(1, _int("MAX_QUEUE_SIZE", 8)))
    max_request_body_mib: float = field(
        default_factory=lambda: max(0.05, _float("MAX_REQUEST_BODY_MIB", 8.0))
    )
    max_loaded_models: int = field(default_factory=lambda: max(1, _int("MAX_LOADED_MODELS", 1)))
    memory_budget_gb: float = field(
        default_factory=lambda: max(0.5, _float("MEMORY_BUDGET_GB", 10.0))
    )
    memory_headroom_gb: float = field(
        default_factory=lambda: max(1.0, _float("MEMORY_HEADROOM_GB", 1.0))
    )
    model_memory_estimate_gb: float = field(
        default_factory=lambda: max(0.0, _float("MODEL_MEMORY_ESTIMATE_GB", 0.0))
    )
    backend_http_timeout_seconds: float = field(
        default_factory=lambda: max(
            1.0,
            _float(
                "BACKEND_HTTP_TIMEOUT_SECONDS",
                float(os.getenv("REQUEST_TIMEOUT_SECONDS", "600")),
            ),
        )
    )
    chat_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _float("CHAT_TIMEOUT_SECONDS", 300.0))
    )
    stream_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _float("STREAM_TIMEOUT_SECONDS", 300.0))
    )
    embedding_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _float("EMBEDDING_TIMEOUT_SECONDS", 30.0))
    )
    queue_timeout_seconds: float = field(
        default_factory=lambda: max(0.1, _float("QUEUE_TIMEOUT_SECONDS", 90.0))
    )
    shutdown_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _float("SHUTDOWN_TIMEOUT_SECONDS", 30.0))
    )
    model_refresh_seconds: float = field(
        default_factory=lambda: max(1.0, _float("MODEL_REFRESH_SECONDS", 15.0))
    )
    circuit_failure_threshold: int = field(
        default_factory=lambda: max(1, _int("CIRCUIT_FAILURE_THRESHOLD", 3))
    )
    circuit_recovery_seconds: float = field(
        default_factory=lambda: max(1.0, _float("CIRCUIT_RECOVERY_SECONDS", 15.0))
    )
    # A half-open trial request that exits without a verdict (client
    # disconnect, admission rejection, cancellation) must not wedge the
    # circuit: after this timeout a fresh trial is allowed (GW-15).
    circuit_trial_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _float("CIRCUIT_TRIAL_TIMEOUT_SECONDS", 60.0))
    )
    default_model: str = field(default_factory=_default_model)
    embedding_model: str = field(default_factory=_embedding_model)
    ollama_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
    )
    # Explicit inference backend selector ("ollama" or "llamacpp"). Empty
    # keeps the legacy derivation: LLAMACPP_URL / LLAMACPP_MANAGED selects
    # llama.cpp, anything else falls back to Ollama.
    backend: str = field(default_factory=lambda: os.getenv("INFERENCE_BACKEND", "").strip().lower())
    providers_config_file: Path | None = field(
        default_factory=lambda: _optional_path("INFERENCE_PROVIDERS_CONFIG")
    )
    llamacpp_url: str = field(default_factory=lambda: os.getenv("LLAMACPP_URL", "").rstrip("/"))
    llamacpp_managed: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_MANAGED", "false").strip().lower() in {"1", "true", "yes"}
        )
    )
    llamacpp_server: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_SERVER", "llama-server")
    )
    llamacpp_model: str = field(default_factory=lambda: os.getenv("LLAMACPP_MODEL", ""))
    llamacpp_model_map_raw: str = field(default_factory=lambda: os.getenv("LLAMACPP_MODEL_MAP", ""))
    model_directory: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_DIRECTORY", "~/models")).expanduser()
    )
    llamacpp_alias: str = field(default_factory=lambda: os.getenv("LLAMACPP_ALIAS", ""))
    llamacpp_host: str = field(default_factory=lambda: os.getenv("LLAMACPP_HOST", "127.0.0.1"))
    llamacpp_port: int = field(default_factory=lambda: _int("LLAMACPP_PORT", 8081))
    llamacpp_threads: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_THREADS", _available_cores()))
    )
    llamacpp_batch_threads: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_BATCH_THREADS", _available_cores()))
    )
    llamacpp_batch_size: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_BATCH_SIZE", 512))
    )
    llamacpp_ubatch_size: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_UBATCH_SIZE", 128))
    )
    llamacpp_parallel: int = field(default_factory=lambda: max(1, _int("LLAMACPP_PARALLEL", 1)))
    llamacpp_gpu_layers: int = field(default_factory=lambda: max(0, _int("LLAMACPP_GPU_LAYERS", 0)))
    llamacpp_flash_attention: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_FLASH_ATTENTION", "false").strip().lower() in {"1", "true", "yes"}
        )
    )
    # --jinja enables the model's own chat template (tool calling, correct
    # system/assistant roles, reasoning blocks). Without it llama-server uses
    # a generic template that silently degrades agent prompts.
    llamacpp_jinja: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_JINJA", "true").strip().lower() in {"1", "true", "yes"}
        )
    )
    # --metrics exposes llama-server's own Prometheus endpoint so operators can
    # inspect prompt-cache hits, slot utilisation and tokens/s independently.
    llamacpp_metrics: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_METRICS", "true").strip().lower() in {"1", "true", "yes"}
        )
    )
    # --mlock keeps model weights resident on CPU workstations; it is opt-in
    # because constrained hosts can be pushed into OOM by locked pages.
    llamacpp_mlock: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_MLOCK", "false").strip().lower() in {"1", "true", "yes"}
        )
    )
    # "auto" lets recent builds lift reasoning_content out of the message body.
    llamacpp_reasoning_format: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_REASONING_FORMAT", "").strip().lower()
    )
    # `--reasoning` mode: `off` (default; strict JSON, no reasoning-only
    # responses), `on`, or `auto`. `--reasoning-format` controls separation.
    llamacpp_reasoning: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_REASONING", "off").strip().lower() or "off"
    )
    # Optional RoPE extension for GGUFs whose trained window is shorter than the
    # configured context. `yarn` with a scale factor extends a model past its
    # native window; the default Qwen3.5-9B profile needs none because it is
    # natively trained to 262144 tokens.
    llamacpp_rope_scaling: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_ROPE_SCALING", "").strip().lower()
    )
    llamacpp_rope_scale: float = field(default_factory=lambda: _float("LLAMACPP_ROPE_SCALE", 0.0))
    # Embedding pooling mode. llama.cpp requires an OpenAI-compatible pooling
    # type (for example `mean`) when --embedding is enabled.
    llamacpp_pooling: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_POOLING", "").strip().lower()
    )
    # Optional multimodal projector GGUF (`--mmproj`); enables vision inputs on
    # multimodal GGUFs (e.g. Qwen3.5 with a mmproj-*.gguf). Requires a
    # llama-server build with mmproj support; empty disables vision.
    llamacpp_mmproj: str = field(default_factory=lambda: os.getenv("LLAMACPP_MMPROJ", "").strip())
    # Optional speculative-decoding draft model GGUF path. When set and the
    # installed llama-server supports --draft-model, the engine runs a
    # draft-then-verify loop, the largest CPU-only throughput lever available.
    llamacpp_draft_model: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_DRAFT_MODEL", "").strip()
    )
    # Speculative-decoding sampling bounds; emitted only when a draft model is
    # configured. Lower bounds start drafting earlier; both must be positive.
    llamacpp_draft_max_len: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_DRAFT_MAX_LEN", 5))
    )
    llamacpp_draft_min_len: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_DRAFT_MIN_LEN", 5))
    )
    # Optional context size for the speculative-decoding draft model; 0 keeps
    # the engine default and only emits --draft-ctx-size when explicitly set.
    llamacpp_draft_ctx_size: int = field(
        default_factory=lambda: max(0, _int("LLAMACPP_DRAFT_CTX_SIZE", 0))
    )
    # Optional speculative-decoding mode (llama.cpp `--spec-type`): `none` or
    # empty disables drafting; `draft-mtp` selects the Qwen3.5 multi-token
    # prediction drafter, `draft-dspark`/`draft-dflash`/`draft-eagle3` select the
    # equivalent draft families for other targets.
    llamacpp_spec_type: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_SPEC_TYPE", "").strip().lower()
    )
    # Minimum chunk size (tokens) for prefix reuse between related prompts;
    # 0 disables the extra reuse pass.
    llamacpp_cache_reuse: int = field(
        default_factory=lambda: max(0, _int("LLAMACPP_CACHE_REUSE", 0))
    )
    llamacpp_embeddings: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_EMBEDDINGS", "false").strip().lower() in {"1", "true", "yes"}
        )
    )
    llamacpp_cache_prompt: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_CACHE_PROMPT", "true").strip().lower() in {"1", "true", "yes"}
        )
    )
    llamacpp_cache_ram_mib: int = field(
        default_factory=lambda: max(0, _int("LLAMACPP_CACHE_RAM_MIB", 0))
    )
    llamacpp_cache_type_k: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_CACHE_TYPE_K", "")
    )
    llamacpp_cache_type_v: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_CACHE_TYPE_V", "")
    )
    llamacpp_log_file: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_LOG_FILE", "logs/llama-server.log")
    )
    llamacpp_log_max_mib: int = field(
        default_factory=lambda: max(1, _int("LLAMACPP_LOG_MAX_MIB", 50))
    )
    llamacpp_restart_enabled: bool = field(
        default_factory=lambda: (
            os.getenv("LLAMACPP_RESTART_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
        )
    )
    llamacpp_max_restarts: int = field(
        default_factory=lambda: max(0, _int("LLAMACPP_MAX_RESTARTS", 5))
    )
    llamacpp_restart_delay_seconds: float = field(
        default_factory=lambda: max(0.1, _float("LLAMACPP_RESTART_DELAY_SECONDS", 3.0))
    )
    llamacpp_startup_timeout_seconds: float = field(
        default_factory=lambda: max(1.0, _float("LLAMACPP_STARTUP_TIMEOUT_SECONDS", 300.0))
    )
    ollama_keep_alive: str = field(default_factory=lambda: os.getenv("OLLAMA_KEEP_ALIVE", "30m"))
    # Qwen3-family models think by default, which silently consumes the token
    # budget with reasoning. Default to explicit non-thinking unless a request
    # (or this env var) opts in.
    ollama_think_default: bool = field(
        default_factory=lambda: (
            os.getenv("OLLAMA_DEFAULT_THINK", "false").strip().lower() in {"1", "true", "yes"}
        )
    )
    max_context_length: int = field(
        default_factory=lambda: max(512, _int("MAX_CONTEXT_LENGTH", 262144))
    )
    max_output_tokens: int = field(default_factory=lambda: max(1, _int("MAX_OUTPUT_TOKENS", 2048)))
    max_embedding_batch_size: int = field(
        default_factory=lambda: max(1, _int("MAX_EMBEDDING_BATCH_SIZE", 64))
    )

    @property
    def request_timeout_seconds(self) -> float:
        """Backward-compatible alias for the backend transport timeout."""
        return self.backend_http_timeout_seconds

    @property
    def llamacpp_base_url(self) -> str:
        if self.llamacpp_url:
            return self.llamacpp_url
        if self.llamacpp_managed:
            return f"http://{self.llamacpp_host}:{self.llamacpp_port}"
        return ""

    @property
    def active_backend(self) -> str:
        """Active inference backend: "ollama" or "llama.cpp"."""
        if self.backend == "ollama":
            return "ollama"
        if self.backend == "llamacpp":
            return "llama.cpp"
        return "llama.cpp" if self.llamacpp_base_url else "ollama"

    @property
    def llamacpp_model_map(self) -> dict[str, str]:
        entries: dict[str, str] = {}
        for item in self.llamacpp_model_map_raw.split(";"):
            if "=" not in item:
                continue
            model_id, path = item.split("=", 1)
            if model_id.strip() and path.strip():
                entries[model_id.strip()] = path.strip()
        return entries

    @property
    def provider_document(self) -> ProviderDocument | None:
        """Parsed provider/model routing document, or None for legacy mode."""
        return load_provider_document(self.providers_config_file)

    @property
    def model_routes(self) -> dict[str, ModelRoute]:
        document = self.provider_document
        return dict(document.models) if document is not None else {}

    @property
    def models(self) -> tuple[str, ...]:
        routes = self.model_routes
        if routes:
            return tuple(model_id for model_id, route in routes.items() if route.supports("chat"))
        fallback = ",".join(self.llamacpp_model_map) or self.llamacpp_alias
        if not fallback and self.llamacpp_model:
            fallback = _model_id_from_path(self.llamacpp_model)
        fallback = fallback or "qwen3.5-9b"
        return _csv("MODEL_REGISTRY", fallback)

    @property
    def embedding_models(self) -> tuple[str, ...]:
        routes = self.model_routes
        if routes:
            return tuple(
                model_id for model_id, route in routes.items() if route.supports("embeddings")
            )
        if (self.llamacpp_managed or self.llamacpp_url) and not self.llamacpp_embeddings:
            return ()
        return (self.embedding_model,)

    @property
    def default_embedding_model(self) -> str:
        document = self.provider_document
        if document is not None and document.models:
            configured = document.default_embedding_model
            if configured:
                return configured
        return self.embedding_model

    @property
    def inference_models(self) -> tuple[str, ...]:
        if self.model_routes:
            ordered: list[str] = []
            for model in (*self.models, *self.embedding_models):
                if model not in ordered:
                    ordered.append(model)
            return tuple(ordered)
        if (self.llamacpp_managed or self.llamacpp_url) and not self.llamacpp_embeddings:
            return self.models
        return (*self.models, self.embedding_model)

    @property
    def ollama_models(self) -> tuple[str, ...]:
        if self.model_routes:
            return self.inference_models
        return _csv("OLLAMA_MODELS", ",".join(self.inference_models))


settings = Settings()


def validate_provider_config() -> None:
    """Fail startup on an invalid or unreadable provider document."""
    settings.provider_document


def _parse_tenant_quotas(raw: str) -> dict[str, int]:
    """`tenant=number,tenant2=number` -> {tenant: int}. Skips malformed."""
    mapping: dict[str, int] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        tenant, num = entry.split("=", 1)
        tenant = tenant.strip()
        try:
            value = int(num.strip())
        except (ValueError, TypeError):
            continue
        if tenant and value >= 0:
            mapping[tenant] = value
    return mapping


def _parse_tenant_keys(raw: str) -> dict[str, str]:
    """`tenant=key,tenant2=key2` -> {key: tenant}. Skips malformed entries."""
    mapping: dict[str, str] = {}
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        tenant, key = entry.split("=", 1)
        tenant = tenant.strip()
        key = key.strip()
        if tenant and key:
            mapping[key] = tenant
    return mapping


def _validate_limits() -> None:
    """Cross-check numeric limits so a misconfiguration can't make every
    request fail or admit an unsafe budget at runtime."""
    if settings.memory_headroom_gb >= settings.memory_budget_gb and settings.memory_headroom_gb > 0:
        raise RuntimeError(
            f"MEMORY_HEADROOM_GB ({settings.memory_headroom_gb}) must be < "
            f"MEMORY_BUDGET_GB ({settings.memory_budget_gb}) or every request is rejected"
        )
    if settings.max_output_tokens >= settings.max_context_length:
        raise RuntimeError(
            f"MAX_OUTPUT_TOKENS ({settings.max_output_tokens}) must be < "
            f"MAX_CONTEXT_LENGTH ({settings.max_context_length})"
        )
    if (
        settings.chat_timeout_seconds > settings.backend_http_timeout_seconds * 4
        and settings.chat_timeout_seconds > 600
    ):
        # not fatal; surfaced once
        pass
    if settings.memory_budget_gb < 1:
        raise RuntimeError(f"MEMORY_BUDGET_GB ({settings.memory_budget_gb}) is too small")


def validate_security_config() -> None:
    """Fail startup closed unless auth is configured or insecure mode is explicit."""
    has_tenant_keys = bool(_parse_tenant_keys(settings.tenant_api_keys_raw))
    if not settings.api_key and not has_tenant_keys and not settings.allow_insecure_no_auth:
        raise RuntimeError(
            "INFERENCE_API_KEY is required. Or set INFERENCE_TENANT_API_KEYS. "
            "For isolated local development only, set "
            "INFERENCE_ALLOW_INSECURE_NO_AUTH=true explicitly."
        )
    if settings.api_key:
        if not settings.api_key.isascii():
            raise RuntimeError("INFERENCE_API_KEY must be ASCII")
        if len(settings.api_key) < _MIN_API_KEY_LENGTH:
            raise RuntimeError(
                f"INFERENCE_API_KEY must be at least {_MIN_API_KEY_LENGTH} characters"
            )


# Minimum shared-key length to reject trivially weak keys at startup.
_MIN_API_KEY_LENGTH = 8
