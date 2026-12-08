from inference import config
from inference.config import Settings, _available_cores


def test_settings_honor_tunable_env_with_code_defaults(monkeypatch) -> None:
    """Operational tunables honor env (compose/.env profiles), falling back
    to code constants when unset/invalid. Identity fields (port) remain
    code-controlled."""
    monkeypatch.setenv("INFERENCE_PORT", "9090")
    monkeypatch.setenv("MAX_CONCURRENT_REQUESTS", "3")
    monkeypatch.setenv("MAX_QUEUE_SIZE", "4")
    monkeypatch.setenv("CHAT_TIMEOUT_SECONDS", "not-a-number")

    settings = Settings()

    assert settings.port == 8080
    assert settings.max_concurrent_requests == 3
    assert settings.max_queue_size == 4
    assert settings.chat_timeout_seconds == 1800.0  # invalid env -> code default


def test_defaults_are_valid() -> None:
    settings = Settings()

    assert settings.max_concurrent_requests >= 1
    assert settings.max_queue_size >= 1
    assert settings.max_loaded_models >= 1
    assert settings.memory_budget_gb >= 1
    assert settings.memory_headroom_gb >= 1
    assert settings.backend_http_timeout_seconds >= 1
    assert settings.shutdown_timeout_seconds >= 1
    assert settings.max_context_length >= 512
    assert settings.max_output_tokens < settings.max_context_length


def test_managed_llamacpp_workstation_configuration(monkeypatch) -> None:
    monkeypatch.setattr(config, "MODEL_REGISTRY", "", raising=False)

    settings = Settings(
        llamacpp_managed=True,
        llamacpp_url="",
        llamacpp_model="/models/model-00001-of-00004.gguf",
        llamacpp_alias="workstation",
        llamacpp_port=9001,
        max_context_length=131072,
    )

    assert settings.llamacpp_managed
    assert settings.llamacpp_base_url == "http://127.0.0.1:9001"
    assert settings.llamacpp_model.endswith("00001-of-00004.gguf")
    assert settings.models == ("workstation",)
    assert settings.max_context_length == 131072


def test_model_map_registers_multiple_runtime_profiles(monkeypatch) -> None:
    monkeypatch.setattr(config, "MODEL_REGISTRY", "", raising=False)

    settings = Settings(llamacpp_model_map_raw="coder=/models/coder.gguf;chat=/models/chat.gguf")

    assert settings.llamacpp_model_map == {
        "coder": "/models/coder.gguf",
        "chat": "/models/chat.gguf",
    }
    assert settings.models == ("coder", "chat")


def test_context_default_matches_documented_limit() -> None:
    settings = Settings()

    assert settings.max_context_length == 262144


def test_active_backend_reports_ollama_without_llamacpp() -> None:
    settings = Settings(backend="ollama", llamacpp_managed=False, llamacpp_url="")

    assert settings.active_backend == "ollama"


def test_available_cores_respects_cgroup_quota(monkeypatch) -> None:
    monkeypatch.setattr("inference.config._physical_cores", lambda: 8)
    monkeypatch.setattr("inference.config._cpu_quota", lambda: 2)

    assert _available_cores() == 2
