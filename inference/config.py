from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from jarvis_core import env_text

from inference.provider_config import ModelRoute, ProviderDocument, load_provider_document


def _optional_path(name: str) -> Path | None:
    value = os.getenv(name, "").strip()
    return Path(value).expanduser() if value else None


def _optional_float(name: str, default: float = 0.0) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return max(0.0, float(value))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        try:
            return int(float(value))
        except ValueError:
            return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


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


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


DEFAULT_MODEL = "gemma3-4b"
EMBEDDING_MODEL = "nomic-embed-text"
INFERENCE_HOST = "0.0.0.0"
INFERENCE_PORT = 8080
INFERENCE_BACKEND = "llamacpp"
INFERENCE_ALLOW_INSECURE_NO_AUTH = False
RATE_LIMIT_REQUESTS = 0
RATE_LIMIT_WINDOW_SECONDS = 60.0
CORS_ALLOW_ORIGINS_RAW = ""
TENANT_REQUEST_QUOTAS_RAW = os.getenv(
    "INFERENCE_TENANT_REQUEST_QUOTAS", os.getenv("TENANT_REQUEST_QUOTAS", "")
).strip()
TENANT_TOKEN_QUOTAS_RAW = os.getenv(
    "INFERENCE_TENANT_TOKEN_QUOTAS", os.getenv("TENANT_TOKEN_QUOTAS", "")
).strip()
MAX_CONCURRENT_REQUESTS = 4
MAX_QUEUE_SIZE = 64
MAX_REQUEST_BODY_MIB = 8.0
MAX_LOADED_MODELS = 1
MEMORY_BUDGET_GB = 56.0
MEMORY_HEADROOM_GB = 4.0
MODEL_MEMORY_ESTIMATE_GB = 0.0
BACKEND_HTTP_TIMEOUT_SECONDS = 1800.0
CHAT_TIMEOUT_SECONDS = 1800.0
STREAM_TIMEOUT_SECONDS = 1800.0
EMBEDDING_TIMEOUT_SECONDS = 30.0
QUEUE_TIMEOUT_SECONDS = 300.0
SHUTDOWN_TIMEOUT_SECONDS = 30.0
MODEL_REFRESH_SECONDS = 15.0
CIRCUIT_FAILURE_THRESHOLD = 3
CIRCUIT_RECOVERY_SECONDS = 15.0
CIRCUIT_TRIAL_TIMEOUT_SECONDS = 60.0
OLLAMA_URL = "http://ollama:11434"
LLAMACPP_URL = os.getenv("LLAMACPP_URL", "")
LLAMACPP_MANAGED = False
LLAMACPP_SERVER = "/usr/local/bin/llama-server"
LLAMACPP_MODEL = "~/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf"
LLAMACPP_MODEL_MAP_RAW = ""
MODEL_DIRECTORY = Path(os.getenv("MODEL_DIRECTORY", "~/models")).expanduser()
LLAMACPP_ALIAS = "gemma3-4b"
LLAMACPP_HOST = "127.0.0.1"
LLAMACPP_PORT = 8081
LLAMACPP_THREADS = 12
LLAMACPP_BATCH_THREADS = 12
LLAMACPP_BATCH_SIZE = 1024
LLAMACPP_UBATCH_SIZE = 1024
LLAMACPP_PARALLEL = 4
LLAMACPP_GPU_LAYERS = 0
LLAMACPP_FLASH_ATTENTION = True
LLAMACPP_JINJA = True
LLAMACPP_METRICS = True
LLAMACPP_MLOCK = False
LLAMACPP_REASONING_FORMAT = "none"
LLAMACPP_REASONING = "off"
LLAMACPP_ROPE_SCALING = ""
LLAMACPP_ROPE_SCALE = 0.0
LLAMACPP_POOLING = ""
LLAMACPP_MMPROJ = ""
LLAMACPP_DRAFT_MODEL = ""
LLAMACPP_DRAFT_MAX_LEN = 6
LLAMACPP_DRAFT_MIN_LEN = 2
LLAMACPP_DRAFT_CTX_SIZE = 0
LLAMACPP_SPEC_TYPE = ""
LLAMACPP_CACHE_REUSE = 256
LLAMACPP_EMBEDDINGS = False
LLAMACPP_CACHE_PROMPT = True
LLAMACPP_CACHE_RAM_MIB = 0
LLAMACPP_CACHE_TYPE_K = "q8_0"
LLAMACPP_CACHE_TYPE_V = "q8_0"
LLAMACPP_LOG_FILE = "logs/llama-server.log"
LLAMACPP_LOG_MAX_MIB = 50
LLAMACPP_RESTART_ENABLED = True
LLAMACPP_MAX_RESTARTS = 5
LLAMACPP_RESTART_DELAY_SECONDS = 3.0
LLAMACPP_STARTUP_TIMEOUT_SECONDS = 300.0
OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_DEFAULT_THINK = False
MAX_CONTEXT_LENGTH = 262144
MAX_OUTPUT_TOKENS = 32768
MAX_EMBEDDING_BATCH_SIZE = 64
MODEL_REGISTRY = env_text("MODEL_REGISTRY")
OLLAMA_MODELS = env_text("OLLAMA_MODELS")


def _read_api_key() -> str:
    """Shared API key from INFERENCE_API_KEY_FILE (preferred) or the env var.

    A missing/unreadable key file must not crash import-time Settings
    construction when a valid INFERENCE_API_KEY is also set; fall back to
    the env var instead of raising a raw FileNotFoundError.
    """
    key_file = os.getenv("INFERENCE_API_KEY_FILE", "").strip()
    if key_file:
        try:
            value = Path(key_file).expanduser().read_text().strip()
        except OSError:
            value = ""
        if value:
            return value
    return os.getenv("INFERENCE_API_KEY", "").strip()


@dataclass
class Settings:
    host: str = INFERENCE_HOST
    port: int = INFERENCE_PORT
    api_key: str = field(default_factory=_read_api_key)
    rate_limit_requests: int = field(
        default_factory=lambda: _env_int("RATE_LIMIT_REQUESTS", RATE_LIMIT_REQUESTS)
    )
    rate_limit_window_seconds: float = field(
        default_factory=lambda: _env_float("RATE_LIMIT_WINDOW_SECONDS", RATE_LIMIT_WINDOW_SECONDS)
    )
    # Short cache for the unauthenticated /ready probe (0 disables).
    ready_cache_seconds: float = field(
        default_factory=lambda: _env_float("READY_CACHE_SECONDS", 2.0)
    )
    cors_allow_origins_raw: str = field(
        default_factory=lambda: os.getenv("CORS_ALLOW_ORIGINS_RAW", CORS_ALLOW_ORIGINS_RAW).strip()
    )
    tenant_request_quotas_raw: str = TENANT_REQUEST_QUOTAS_RAW
    tenant_token_quotas_raw: str = TENANT_TOKEN_QUOTAS_RAW
    # Quota period / reset semantic. 0.0 = lifetime quota (backward compatible).
    # >0.0 = rolling per-tenant window in seconds for both request + token
    # quotas; accurate `Retry-After`. Suggested periods: 60, 3600, 86400,
    # 2592000. Calendar resets not used; rolling expiry. Env:
    # INFERENCE_TENANT_QUOTA_PERIOD_SECONDS when provided by launcher.
    tenant_quota_period_seconds: float = field(
        default_factory=lambda: _optional_float("INFERENCE_TENANT_QUOTA_PERIOD_SECONDS", 0.0)
    )
    sd_server_url: str = field(
        default_factory=lambda: (
            os.getenv("SD_SERVER_URL", "http://sd-server:8080").strip().rstrip("/")
            or "http://sd-server:8080"
        )
    )
    sd_server_api_key: str = field(
        default_factory=lambda: os.getenv("SD_SERVER_API_KEY", "").strip()
    )
    sd_timeout_seconds: float = field(
        default_factory=lambda: _env_float("SD_TIMEOUT_SECONDS", 600.0)
    )
    # Origin presented on gateway->sd-server calls: sd.cpp rejects requests
    # whose Host/Origin isn't in its --cors-origins allowlist (403), and the
    # service-name Host (sd-server:8080) is not on it. Defaults to the same
    # origin the entrypoint allowlists for cross-container workers.
    sd_cors_origin: str = field(
        default_factory=lambda: (
            os.getenv("SD_CORS_ORIGIN", "").strip()
            or (os.getenv("SD_CORS_ORIGINS", "").split(",")[0].strip())
            or "http://host.docker.internal:8095"
        )
    )
    # Always-available OCR sidecar fronted by this gateway.
    ocr_server_url: str = field(
        default_factory=lambda: (
            os.getenv("OCR_SERVER_URL", "http://ocr-server:8080").strip().rstrip("/")
            or "http://ocr-server:8080"
        )
    )
    ocr_api_key: str = field(default_factory=lambda: os.getenv("OCR_API_KEY", "").strip())
    ocr_timeout_seconds: float = field(
        default_factory=lambda: _env_float("OCR_TIMEOUT_SECONDS", 120.0)
    )
    ocr_max_upload_mib: int = field(default_factory=lambda: _env_int("OCR_MAX_UPLOAD_MIB", 10))
    # Optional speech synthesis engine (TTS) fronted by this gateway.
    tts_server_url: str = field(
        default_factory=lambda: (
            os.getenv("TTS_SERVER_URL", "http://tts-server:8080").strip().rstrip("/")
            or "http://tts-server:8080"
        )
    )
    tts_server_api_key: str = field(
        default_factory=lambda: os.getenv("TTS_SERVER_API_KEY", "").strip()
    )
    tts_timeout_seconds: float = field(
        default_factory=lambda: _env_float("TTS_TIMEOUT_SECONDS", 300.0)
    )
    # Optional speech-to-text engine (whisper.cpp server) fronted by this gateway.
    whisper_server_url: str = field(
        default_factory=lambda: (
            os.getenv("WHISPER_SERVER_URL", "http://whisper-server:8080").strip().rstrip("/")
            or "http://whisper-server:8080"
        )
    )
    whisper_server_api_key: str = field(
        default_factory=lambda: os.getenv("WHISPER_SERVER_API_KEY", "").strip()
    )
    whisper_timeout_seconds: float = field(
        default_factory=lambda: _env_float("WHISPER_TIMEOUT_SECONDS", 1800.0)
    )
    admin_api_key: str = field(
        default_factory=lambda: os.getenv("INFERENCE_ADMIN_API_KEY", "").strip()
    )
    tenant_api_keys_raw: str = field(
        default_factory=lambda: os.getenv("INFERENCE_TENANT_API_KEYS", "").strip()
    )
    # The shared global key doubles as the admin credential by default
    # (backward compatible single-key deployments). Set
    # INFERENCE_SHARED_KEY_ADMIN=false to restrict admin to
    # INFERENCE_ADMIN_API_KEY so the shared inference key cannot
    # load/unload models or read every tenant's runs.
    shared_key_is_admin: bool = field(
        default_factory=lambda: (
            os.getenv("INFERENCE_SHARED_KEY_ADMIN", "true").strip().lower()
            not in {"0", "false", "no"}
        )
    )
    # Deployment security switch: explicit opt-in for isolated local dev.
    # This is NOT a tunable policy default; it only relaxes key requirement
    # when set deliberately in the environment for a non-production instance.
    allow_insecure_no_auth: bool = field(
        default_factory=lambda: (
            os.getenv("INFERENCE_ALLOW_INSECURE_NO_AUTH", "false").strip().lower()
            in {"1", "true", "yes"}
        )
    )
    max_concurrent_requests: int = field(
        default_factory=lambda: _env_int("MAX_CONCURRENT_REQUESTS", MAX_CONCURRENT_REQUESTS)
    )
    max_queue_size: int = field(default_factory=lambda: _env_int("MAX_QUEUE_SIZE", MAX_QUEUE_SIZE))
    task_retention_seconds: int = field(
        default_factory=lambda: _env_int("TASK_RETENTION_SECONDS", 604800)
    )
    idempotency_retention_seconds: int = field(
        default_factory=lambda: _env_int("IDEMPOTENCY_RETENTION_SECONDS", 86400)
    )
    task_max_terminal_records: int = field(
        default_factory=lambda: _env_int("TASK_MAX_TERMINAL_RECORDS", 5000)
    )
    max_request_body_mib: float = field(
        default_factory=lambda: _env_float("MAX_REQUEST_BODY_MIB", MAX_REQUEST_BODY_MIB)
    )
    max_loaded_models: int = field(
        default_factory=lambda: _env_int("MAX_LOADED_MODELS", MAX_LOADED_MODELS)
    )
    memory_budget_gb: float = field(
        default_factory=lambda: _env_float("MEMORY_BUDGET_GB", MEMORY_BUDGET_GB)
    )
    memory_headroom_gb: float = field(
        default_factory=lambda: _env_float("MEMORY_HEADROOM_GB", MEMORY_HEADROOM_GB)
    )
    model_memory_estimate_gb: float = MODEL_MEMORY_ESTIMATE_GB
    backend_http_timeout_seconds: float = field(
        default_factory=lambda: _env_float(
            "BACKEND_HTTP_TIMEOUT_SECONDS", BACKEND_HTTP_TIMEOUT_SECONDS
        )
    )
    chat_timeout_seconds: float = field(
        default_factory=lambda: _env_float("CHAT_TIMEOUT_SECONDS", CHAT_TIMEOUT_SECONDS)
    )
    stream_timeout_seconds: float = field(
        default_factory=lambda: _env_float("STREAM_TIMEOUT_SECONDS", STREAM_TIMEOUT_SECONDS)
    )
    embedding_timeout_seconds: float = field(
        default_factory=lambda: _env_float("EMBEDDING_TIMEOUT_SECONDS", EMBEDDING_TIMEOUT_SECONDS)
    )
    queue_timeout_seconds: float = field(
        default_factory=lambda: _env_float("QUEUE_TIMEOUT_SECONDS", QUEUE_TIMEOUT_SECONDS)
    )
    shutdown_timeout_seconds: float = field(
        default_factory=lambda: _env_float("SHUTDOWN_TIMEOUT_SECONDS", SHUTDOWN_TIMEOUT_SECONDS)
    )
    model_refresh_seconds: float = field(
        default_factory=lambda: _env_float("MODEL_REFRESH_SECONDS", MODEL_REFRESH_SECONDS)
    )
    circuit_failure_threshold: int = field(
        default_factory=lambda: _env_int("CIRCUIT_FAILURE_THRESHOLD", CIRCUIT_FAILURE_THRESHOLD)
    )
    circuit_recovery_seconds: float = field(
        default_factory=lambda: _env_float("CIRCUIT_RECOVERY_SECONDS", CIRCUIT_RECOVERY_SECONDS)
    )
    circuit_trial_timeout_seconds: float = field(
        default_factory=lambda: _env_float(
            "CIRCUIT_TRIAL_TIMEOUT_SECONDS", CIRCUIT_TRIAL_TIMEOUT_SECONDS
        )
    )
    default_model: str = DEFAULT_MODEL
    embedding_model: str = EMBEDDING_MODEL
    ollama_url: str = OLLAMA_URL
    backend: str = INFERENCE_BACKEND
    providers_config_file: Path | None = field(
        default_factory=lambda: _optional_path("INFERENCE_PROVIDERS_CONFIG")
    )
    llamacpp_url: str = LLAMACPP_URL
    llamacpp_managed: bool = LLAMACPP_MANAGED
    llamacpp_server: str = LLAMACPP_SERVER
    llamacpp_model: str = LLAMACPP_MODEL
    llamacpp_model_map_raw: str = LLAMACPP_MODEL_MAP_RAW
    model_directory: Path = MODEL_DIRECTORY
    llamacpp_alias: str = LLAMACPP_ALIAS
    llamacpp_host: str = LLAMACPP_HOST
    llamacpp_port: int = LLAMACPP_PORT
    llamacpp_threads: int = LLAMACPP_THREADS
    llamacpp_batch_threads: int = LLAMACPP_BATCH_THREADS
    llamacpp_batch_size: int = LLAMACPP_BATCH_SIZE
    llamacpp_ubatch_size: int = LLAMACPP_UBATCH_SIZE
    llamacpp_parallel: int = LLAMACPP_PARALLEL
    llamacpp_gpu_layers: int = LLAMACPP_GPU_LAYERS
    llamacpp_flash_attention: bool = LLAMACPP_FLASH_ATTENTION
    llamacpp_jinja: bool = LLAMACPP_JINJA
    llamacpp_metrics: bool = LLAMACPP_METRICS
    llamacpp_mlock: bool = LLAMACPP_MLOCK
    llamacpp_reasoning_format: str = LLAMACPP_REASONING_FORMAT
    llamacpp_reasoning: str = LLAMACPP_REASONING
    llamacpp_rope_scaling: str = LLAMACPP_ROPE_SCALING
    llamacpp_rope_scale: float = LLAMACPP_ROPE_SCALE
    llamacpp_pooling: str = LLAMACPP_POOLING
    llamacpp_mmproj: str = LLAMACPP_MMPROJ
    llamacpp_draft_model: str = LLAMACPP_DRAFT_MODEL
    llamacpp_draft_max_len: int = LLAMACPP_DRAFT_MAX_LEN
    llamacpp_draft_min_len: int = LLAMACPP_DRAFT_MIN_LEN
    llamacpp_draft_ctx_size: int = LLAMACPP_DRAFT_CTX_SIZE
    llamacpp_spec_type: str = LLAMACPP_SPEC_TYPE
    llamacpp_lazy_mode: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_LAZY_MODE", "").strip()
    )
    llamacpp_spec_draft_p_min: float = field(
        default_factory=lambda: _optional_float("LLAMACPP_SPEC_DRAFT_P_MIN", 0.0)
    )
    llamacpp_cache_reuse: int = LLAMACPP_CACHE_REUSE
    llamacpp_embeddings: bool = LLAMACPP_EMBEDDINGS
    llamacpp_cache_prompt: bool = LLAMACPP_CACHE_PROMPT
    llamacpp_cache_ram_mib: int = LLAMACPP_CACHE_RAM_MIB
    llamacpp_cache_type_k: str = LLAMACPP_CACHE_TYPE_K
    llamacpp_cache_type_v: str = LLAMACPP_CACHE_TYPE_V
    llamacpp_log_file: str = LLAMACPP_LOG_FILE
    llamacpp_log_max_mib: int = LLAMACPP_LOG_MAX_MIB
    llamacpp_restart_enabled: bool = LLAMACPP_RESTART_ENABLED
    llamacpp_max_restarts: int = LLAMACPP_MAX_RESTARTS
    llamacpp_restart_delay_seconds: float = LLAMACPP_RESTART_DELAY_SECONDS
    llamacpp_startup_timeout_seconds: float = LLAMACPP_STARTUP_TIMEOUT_SECONDS
    ollama_keep_alive: str = OLLAMA_KEEP_ALIVE
    ollama_think_default: bool = OLLAMA_DEFAULT_THINK
    max_context_length: int = field(
        default_factory=lambda: _env_int("MAX_CONTEXT_LENGTH", MAX_CONTEXT_LENGTH)
    )
    max_output_tokens: int = field(
        default_factory=lambda: _env_int("MAX_OUTPUT_TOKENS", MAX_OUTPUT_TOKENS)
    )
    max_embedding_batch_size: int = field(
        default_factory=lambda: _env_int("MAX_EMBEDDING_BATCH_SIZE", MAX_EMBEDDING_BATCH_SIZE)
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
    def model_roles(self) -> dict[str, str | None]:
        """Three-category workload roles (smaller/coding/remote).

        Defaults preserve legacy behavior: smaller/default = configured default_model,
        coding = existing 'coding' alias (or default_model), remote = opt-in only.
        """
        doc = self.provider_document
        configured = dict(doc.model_roles) if doc is not None else {}
        aliases = self.model_aliases
        smaller = configured.get("smaller") or aliases.get("smaller") or self.default_model
        coding = configured.get("coding") or aliases.get("coding") or self.default_model
        remote = configured.get("remote") or aliases.get("remote") or None
        # Only expose remote when it resolves to a known model/alias or is explicitly set.
        if remote and doc is not None and remote not in doc.models and remote not in aliases:
            remote = None
        return {"smaller": smaller, "coding": coding, "remote": remote}

    @property
    def workload_defaults(self) -> dict[str, dict[str, str]]:
        """Default workload -> role/policy mapping. Existing workloads stay local."""
        defaults = {
            "scheduled_automation": {"role": "smaller", "policy": "local_only"},
            "background_jobs": {"role": "smaller", "policy": "local_only"},
            "classification": {"role": "smaller", "policy": "local_first"},
            "summarization": {"role": "smaller", "policy": "local_first"},
            "normal_coding": {"role": "coding", "policy": "local_first"},
            "complex_coding": {"role": "remote", "policy": "local_first"},
            "advanced_reasoning": {"role": "remote", "policy": "local_first"},
            "sensitive_private": {"role": "smaller", "policy": "local_only"},
            "finance": {"profile": "finance", "policy": "local_first"},
        }
        doc = self.provider_document
        if doc is not None:
            for name, cfg in (doc.workloads or {}).items():
                base = dict(defaults.get(name, {"role": "smaller", "policy": "local_first"}))
                for k in ("role", "policy", "profile"):
                    v = cfg.get(k)
                    if isinstance(v, str) and v.strip():
                        base[k] = v.strip()
                if "profile" in base and base["profile"]:
                    # A profile workload selects the profile target, not a role.
                    base.pop("role", None)
                defaults[name] = base
        return defaults

    @property
    def model_routes(self) -> dict[str, ModelRoute]:
        document = self.provider_document
        return dict(document.models) if document is not None else {}

    @property
    def model_aliases(self) -> dict[str, str]:
        """Role aliases (alias -> concrete model id) from the provider document."""
        document = self.provider_document
        return dict(document.aliases) if document is not None else {}

    @property
    def models(self) -> tuple[str, ...]:
        document = self.provider_document
        if document is not None and document.models:
            return document.chat_models
        routes = self.model_routes
        if routes:
            return tuple(model_id for model_id, route in routes.items() if route.supports("chat"))
        fallback = ",".join(self.llamacpp_model_map) or self.llamacpp_alias
        if not fallback and self.llamacpp_model:
            fallback = _model_id_from_path(self.llamacpp_model)
        fallback = fallback or "gemma3-4b"
        return _split_csv(MODEL_REGISTRY or fallback)

    @property
    def embedding_models(self) -> tuple[str, ...]:
        document = self.provider_document
        if document is not None and document.models:
            return document.embedding_models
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
        return _split_csv(OLLAMA_MODELS or ",".join(self.inference_models))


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
    # Admission bounds must be positive; `asyncio.Queue(maxsize=0)` means
    # UNBOUNDED, so a `MAX_QUEUE_SIZE=0` (or negative concurrency/body limit)
    # would silently disable the bounded-queue / capacity guarantees.
    if settings.max_concurrent_requests < 1:
        raise RuntimeError(
            f"MAX_CONCURRENT_REQUESTS ({settings.max_concurrent_requests}) must be >= 1"
        )
    if settings.max_queue_size < 1:
        raise RuntimeError(
            f"MAX_QUEUE_SIZE ({settings.max_queue_size}) must be >= 1 (0 means unbounded)"
        )
    if not math.isfinite(settings.max_request_body_mib) or settings.max_request_body_mib <= 0:
        raise RuntimeError(f"MAX_REQUEST_BODY_MIB ({settings.max_request_body_mib}) must be > 0")
    for name, value in (
        ("MEMORY_BUDGET_GB", settings.memory_budget_gb),
        ("BACKEND_HTTP_TIMEOUT_SECONDS", settings.backend_http_timeout_seconds),
        ("CHAT_TIMEOUT_SECONDS", settings.chat_timeout_seconds),
        ("STREAM_TIMEOUT_SECONDS", settings.stream_timeout_seconds),
        ("EMBEDDING_TIMEOUT_SECONDS", settings.embedding_timeout_seconds),
        ("OCR_TIMEOUT_SECONDS", settings.ocr_timeout_seconds),
        ("SHUTDOWN_TIMEOUT_SECONDS", settings.shutdown_timeout_seconds),
    ):
        if value is None or not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"{name} must be a finite number > 0 (got {value})")
    if not math.isfinite(settings.memory_headroom_gb) or settings.memory_headroom_gb < 0:
        raise RuntimeError(
            f"MEMORY_HEADROOM_GB must be a finite number >= 0 (got {settings.memory_headroom_gb})"
        )
    if (
        not math.isfinite(settings.tenant_quota_period_seconds)
        or settings.tenant_quota_period_seconds < 0
    ):
        raise RuntimeError("INFERENCE_TENANT_QUOTA_PERIOD_SECONDS must be finite and >= 0")
    for name, value in (
        ("RATE_LIMIT_WINDOW_SECONDS", settings.rate_limit_window_seconds),
        ("SD_TIMEOUT_SECONDS", settings.sd_timeout_seconds),
        ("TTS_TIMEOUT_SECONDS", settings.tts_timeout_seconds),
        ("WHISPER_TIMEOUT_SECONDS", settings.whisper_timeout_seconds),
        ("QUEUE_TIMEOUT_SECONDS", settings.queue_timeout_seconds),
        ("MODEL_REFRESH_SECONDS", settings.model_refresh_seconds),
        ("CIRCUIT_RECOVERY_SECONDS", settings.circuit_recovery_seconds),
        ("CIRCUIT_TRIAL_TIMEOUT_SECONDS", settings.circuit_trial_timeout_seconds),
        ("LLAMACPP_RESTART_DELAY_SECONDS", settings.llamacpp_restart_delay_seconds),
        ("LLAMACPP_STARTUP_TIMEOUT_SECONDS", settings.llamacpp_startup_timeout_seconds),
    ):
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError(f"{name} must be a finite number > 0 (got {value})")
    for name, value in (
        ("LLAMACPP_ROPE_SCALE", settings.llamacpp_rope_scale),
        ("MODEL_MEMORY_ESTIMATE_GB", settings.model_memory_estimate_gb),
    ):
        if not math.isfinite(value) or value < 0:
            raise RuntimeError(f"{name} must be a finite number >= 0 (got {value})")
    if not math.isfinite(settings.ready_cache_seconds) or settings.ready_cache_seconds < 0:
        raise RuntimeError("READY_CACHE_SECONDS must be finite and >= 0")
    if settings.rate_limit_requests < 0:
        raise RuntimeError("RATE_LIMIT_REQUESTS must be >= 0 (0 disables rate limiting)")
    for name, value in (
        ("MAX_LOADED_MODELS", settings.max_loaded_models),
        ("CIRCUIT_FAILURE_THRESHOLD", settings.circuit_failure_threshold),
        ("OCR_MAX_UPLOAD_MIB", settings.ocr_max_upload_mib),
        ("MAX_CONTEXT_LENGTH", settings.max_context_length),
        ("MAX_OUTPUT_TOKENS", settings.max_output_tokens),
        ("MAX_EMBEDDING_BATCH_SIZE", settings.max_embedding_batch_size),
    ):
        if value < 1:
            raise RuntimeError(f"{name} must be >= 1 (got {value})")
    for name, value in (
        ("TASK_RETENTION_SECONDS", settings.task_retention_seconds),
        ("IDEMPOTENCY_RETENTION_SECONDS", settings.idempotency_retention_seconds),
        ("TASK_MAX_TERMINAL_RECORDS", settings.task_max_terminal_records),
    ):
        if value < 1:
            raise RuntimeError(f"{name} must be >= 1 (got {value})")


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
        if settings.api_key.startswith("<"):
            raise RuntimeError(
                "INFERENCE_API_KEY still contains the <long-random-secret> placeholder "
                "from .env.example; set a real random secret before deploying"
            )
        if len(settings.api_key) < _MIN_API_KEY_LENGTH:
            raise RuntimeError(
                f"INFERENCE_API_KEY must be at least {_MIN_API_KEY_LENGTH} characters"
            )
    admin_key = (settings.admin_api_key or "").strip()
    if admin_key:
        if not admin_key.isascii():
            raise RuntimeError("INFERENCE_ADMIN_API_KEY must be ASCII")
        if admin_key.startswith("<"):
            raise RuntimeError(
                "INFERENCE_ADMIN_API_KEY still contains a placeholder; set a real secret"
            )
        if len(admin_key) < _MIN_API_KEY_LENGTH:
            raise RuntimeError(
                f"INFERENCE_ADMIN_API_KEY must be at least {_MIN_API_KEY_LENGTH} characters"
            )
    if (
        not settings.allow_insecure_no_auth
        and settings.api_key
        and not settings.shared_key_is_admin
        and not admin_key
    ):
        raise RuntimeError(
            "INFERENCE_SHARED_KEY_ADMIN=false requires INFERENCE_ADMIN_API_KEY "
            "so admin operations remain reachable"
        )


# Minimum shared-key length to reject trivially weak keys at startup.
_MIN_API_KEY_LENGTH = 8
