from inference.config import Settings


def test_optiplex_defaults(monkeypatch) -> None:
    # Config is code-controlled; environment no longer overrides tunables.
    for name in (
        "DEFAULT_MODEL",
        "LLAMACPP_ALIAS",
        "LLAMACPP_MODEL",
        "LLAMACPP_MODEL_MAP",
        "MAX_CONCURRENT_REQUESTS",
        "MODEL_REGISTRY",
    ):
        monkeypatch.setenv(name, "definitely-not-used")
    configured = Settings()

    assert configured.max_concurrent_requests == 4
    assert configured.max_loaded_models == 1
    assert configured.memory_headroom_gb >= 1
    assert configured.default_model == "qwen3.5-4b"
    # Big-task headroom: non-streaming chat/backend totals allow long
    # single-turn generations; streaming stays idle-based (per-chunk gap).
    assert configured.chat_timeout_seconds == 1800.0
    assert configured.backend_http_timeout_seconds == 1800.0
    assert configured.stream_timeout_seconds == 600.0
