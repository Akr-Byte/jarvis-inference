from inference.config import Settings


def test_optiplex_defaults(monkeypatch) -> None:
    for name in ("DEFAULT_MODEL", "LLAMACPP_ALIAS", "LLAMACPP_MODEL", "LLAMACPP_MODEL_MAP"):
        monkeypatch.delenv(name, raising=False)
    configured = Settings()

    assert configured.max_concurrent_requests == 1
    assert configured.max_loaded_models == 1
    assert configured.memory_headroom_gb >= 1
    assert configured.default_model == "qwen3-30b-a3b-q6"
