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
    assert configured.default_model == "qwen3.5-9b"
