"""Audio passthrough API tests (upstream engines are faked)."""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi.testclient import TestClient

from inference.main import app
from inference.scheduler import scheduler


class FakeResponse:
    def __init__(self, status_code=200, content=b"", content_type="application/json"):
        self.status_code = status_code
        self.content = content
        self.headers = {"content-type": content_type}

    async def aread(self) -> bytes:
        return self.content

    def json(self):
        import json

        return json.loads(self.content)


class FakeClient:
    def __init__(self, response: FakeResponse | None = None, error: Exception | None = None):
        self.response = response or FakeResponse()
        self.error = error
        self.calls: list[tuple[str, str, dict]] = []

    async def post(self, url: str, **kwargs):
        self.calls.append(("POST", url, kwargs))
        if self.error:
            raise self.error
        return self.response

    async def get(self, url: str, **kwargs):
        self.calls.append(("GET", url, kwargs))
        if self.error:
            raise self.error
        return self.response

    async def aclose(self) -> None:
        return None


def _patch_audio(monkeypatch, client: FakeClient) -> None:
    from inference.api import audio

    @asynccontextmanager
    async def admit(**kwargs):
        yield

    async def no_record(**kwargs):
        return None

    monkeypatch.setattr(audio, "_client", lambda: client)
    monkeypatch.setattr(audio, "arecord_run", no_record)
    monkeypatch.setattr(scheduler, "admit_service_task", admit)
    monkeypatch.setattr(scheduler, "validate_service_capability", lambda *a, **k: None)


def test_speech_is_proxied(monkeypatch):
    client = FakeClient(FakeResponse(200, b"RIFF-fake-wav", "audio/wav"))
    _patch_audio(monkeypatch, client)
    response = TestClient(app).post(
        "/v1/audio/speech",
        json={"model": "speech", "input": "hello world", "voice": "en", "response_format": "wav"},
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "audio/wav"
    assert response.content == b"RIFF-fake-wav"
    assert client.calls[0][1].endswith("/v1/audio/speech")


def test_speech_requires_input(monkeypatch):
    _patch_audio(monkeypatch, FakeClient())
    response = TestClient(app).post("/v1/audio/speech", json={"model": "speech"})
    assert response.status_code == 400


def test_speech_upstream_timeout(monkeypatch):
    _patch_audio(monkeypatch, FakeClient(error=httpx.TimeoutException("slow")))
    response = TestClient(app).post("/v1/audio/speech", json={"model": "speech", "input": "hello"})
    assert response.status_code == 504


def test_transcription_is_proxied(monkeypatch):
    client = FakeClient(FakeResponse(200, b'{"text":"hello","language":"en"}', "application/json"))
    _patch_audio(monkeypatch, client)
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        files={"file": ("speech.wav", b"RIFF-fake", "audio/wav")},
        data={"model": "transcription", "language": "en"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "hello"
    assert client.calls[0][1].endswith("/v1/audio/transcriptions")


def test_transcription_requires_file(monkeypatch):
    _patch_audio(monkeypatch, FakeClient())
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        files={"file": ("speech.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400


def test_audio_status_reports_upstreams(monkeypatch):
    client = FakeClient(FakeResponse(200, b'{"status":"ok","engine":"espeak"}', "application/json"))
    _patch_audio(monkeypatch, client)
    response = TestClient(app).get("/v1/inference/audio-status")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["speech"]["available"] is True
    assert body["transcription"]["available"] is True
    assert len(client.calls) == 2
