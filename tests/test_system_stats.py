"""System-stats endpoint: shape, auth, rates, graceful GPU/context absence."""

from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _reset_rates_state():
    from inference.api import system_stats as ss

    saved = ss._PREV
    ss._PREV = None
    yield
    ss._PREV = saved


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
