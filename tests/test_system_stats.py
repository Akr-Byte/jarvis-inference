"""System-stats endpoint: shape, auth, rates, graceful GPU/context absence."""

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _reset_rates_state():
    from inference.api import system_stats as ss

    saved = ss._PREV
    saved_cache = dict(ss._STATS_CACHE)
    ss._PREV = None
    ss._STATS_CACHE.clear()
    ss._STATS_CACHE.update({"at": 0.0, "value": None})
    yield
    ss._PREV = saved
    ss._STATS_CACHE.clear()
    ss._STATS_CACHE.update(saved_cache)


def test_parse_gpu_csv():
    from inference.api.system_stats import _parse_gpu_csv

    stats = _parse_gpu_csv("NVIDIA Test, 55, 1024, 8192, 61, 120.5, 250")
    assert stats["name"] == "NVIDIA Test"
    assert stats["utilization_pct"] == 55.0
    assert stats["memory_used_mb"] == 1024.0
    assert stats["temperature_c"] == 61.0
    assert _parse_gpu_csv("garbage") is None
    assert _parse_gpu_csv("") is None


def test_collect_system_stats_shape_and_rates(monkeypatch):
    from inference.api import system_stats as ss

    counters = {
        "disk": SimpleNamespace(read_bytes=1000, write_bytes=2000, read_count=10, write_count=20),
        "net": SimpleNamespace(bytes_recv=3000, bytes_sent=4000, packets_recv=30, packets_sent=40),
    }
    monkeypatch.setattr(ss.psutil, "disk_io_counters", lambda: counters["disk"])
    monkeypatch.setattr(ss.psutil, "net_io_counters", lambda: counters["net"])
    monkeypatch.setattr(ss, "_gpu_stats", lambda: None)
    monkeypatch.setattr(ss, "_provider_context_slots", lambda: [])
    monkeypatch.setattr(
        ss,
        "_context_slots",
        lambda: {
            "available": True,
            "slots": [
                {
                    "slot_id": 0,
                    "n_ctx": 262144,
                    "used_tokens": 997,
                    "fill_pct": 0.38,
                    "is_processing": False,
                }
            ],
            "total_ctx": 262144,
            "used_ctx": 997,
            "fill_pct": 0.38,
        },
    )

    first = ss.collect_system_stats()
    for key in ("cpu", "memory", "process", "disk", "network", "gpu", "context"):
        assert key in first
    assert first["gpu"] is None  # CPU-only host degrades gracefully
    assert first["disk"]["disk_read_bps"] is None  # no previous sample yet
    assert first["context"]["slots"][0]["n_ctx"] == 262144

    counters["disk"].read_bytes += 100_000
    counters["net"].bytes_recv += 50_000
    ss._STATS_CACHE.clear()
    ss._STATS_CACHE.update({"at": 0.0, "value": None})
    second = ss.collect_system_stats()
    assert second["disk"]["disk_read_bps"] is not None
    assert second["disk"]["disk_read_bps"] > 0
    assert second["network"]["net_rx_bps"] is not None
    assert second["network"]["net_rx_bps"] > 0


def test_system_stats_endpoint_requires_auth(monkeypatch):
    from fastapi.testclient import TestClient

    from inference.config import settings
    from inference.main import app

    monkeypatch.setattr(settings, "api_key", "global-key")
    monkeypatch.setattr(settings, "allow_insecure_no_auth", False)
    client = TestClient(app)
    assert client.get("/v1/inference/system-stats").status_code == 401
    ok = client.get(
        "/v1/inference/system-stats",
        headers={"Authorization": "Bearer global-key"},
    )
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert "cpu" in body and "memory" in body and "context" in body


class _FakeSlotsResponse:
    def __init__(self, slots):
        self._slots = slots

    def raise_for_status(self):
        return None

    def json(self):
        return self._slots


def _slot(i, processing=False):
    return {
        "id": i,
        "n_ctx": 131072,
        "n_prompt_tokens": 1000 if processing else 0,
        "is_processing": processing,
    }


def test_provider_context_slots_effective_limits(monkeypatch):
    """Per-model view: backend slots (llama --parallel) vs admission cap
    (providers.yaml) vs effective limit = min(cap, backend slots)."""
    from inference.api import system_stats as ss
    from inference.scheduler import scheduler

    ss._SLOTS_CACHE.clear()
    monkeypatch.setattr(
        scheduler,
        "providers_status",
        lambda: {
            "local": {
                "type": "llamacpp",
                "base_url": "http://small:8080",
                "max_concurrency": 2,
                "models": ["unit-model"],
            },
            "moe": {
                "type": "llamacpp",
                "base_url": "http://moe:8080",
                "max_concurrency": 3,
                "models": ["qwen3-coder-30b-a3b-instruct"],
            },
            "embed": {
                "type": "llamacpp",
                "base_url": "http://embed:8080",
                "max_concurrency": 4,
                "models": ["nomic-embed-text"],
            },
            "sd": {
                "type": "llamacpp",
                "base_url": "http://sd:8080",
                "max_concurrency": 1,
                "models": ["sd"],
            },
            "remote": {
                "type": "openai-compatible",
                "base_url": "http://remote:9000",
                "max_concurrency": 5,
                "models": ["x"],
            },
        },
    )
    slots_by_url = {
        "http://small:8080/slots": [_slot(0, True), _slot(1)],
        "http://moe:8080/slots": [_slot(0, True), _slot(1, True), _slot(2), _slot(3)],
        "http://embed:8080/slots": [_slot(0)],
    }

    def fake_get(url, timeout=None):
        if url not in slots_by_url:
            raise RuntimeError("connection refused")
        return _FakeSlotsResponse(slots_by_url[url])

    monkeypatch.setattr(ss.httpx, "get", fake_get)

    by_provider = {c["provider"]: c for c in ss._provider_context_slots()}
    # Non-llamacpp providers have no backend /slots and are excluded.
    assert set(by_provider) == {"local", "moe", "embed", "sd"}

    local = by_provider["local"]
    assert local["backend_slots"] == 2
    assert local["processing_count"] == 1
    assert local["max_concurrency"] == 2
    assert local["effective_limit"] == 2

    moe = by_provider["moe"]
    assert moe["backend_slots"] == 4  # raised parallel for the big model
    assert moe["processing_count"] == 2
    assert moe["effective_limit"] == 3  # admission cap 3 binds, not backend 4

    embed = by_provider["embed"]
    assert embed["effective_limit"] == 1  # backend slots bind

    sd = by_provider["sd"]
    assert sd["available"] is False
    assert sd["effective_limit"] == 1  # cap only, backend unreachable


def test_ui_shows_per_model_slot_limits():
    """Static contract: UI distinguishes gateway slots, provider caps and
    per-model backend slots (and reads max_concurrency correctly)."""
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "inference" / "static" / "ui.html").read_text(
        encoding="utf-8"
    )
    assert "global slots in use" in html
    assert "running requests" in html
    assert "context_by_provider" in html
    assert "effective_limit" in html
    assert "admission cap" in html
    assert "p.max_concurrency" in html  # registry field name (was concurrency_limit only)
