"""Offline tests for the optional local Wan video backend (mocked pipeline)."""

from __future__ import annotations

import base64
import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from inference.backends.local_video import LocalVideoBackend
from inference.errors import InferenceError


class _FakeFrames:
    def __init__(self, frames: list[Any]) -> None:
        self.frames = frames


class _FakePipeline:
    last_kwargs: dict[str, Any] = {}
    fail = False

    @classmethod
    def from_pretrained(cls, model_id: str, torch_dtype: Any = None) -> _FakePipeline:
        return cls()

    def enable_model_cpu_offload(self) -> None:
        pass

    def __call__(self, **kwargs: Any) -> _FakeFrames:
        type(self).last_kwargs = kwargs
        if type(self).fail:
            raise RuntimeError("boom")
        return _FakeFrames([["frame"] * 3])


@pytest.fixture
def fake_diffusers(monkeypatch: pytest.MonkeyPatch):
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.Generator = object  # only touched when seed is passed
    diffusers = types.ModuleType("diffusers")
    diffusers.WanPipeline = _FakePipeline  # type: ignore[attr-defined]
    diffusers.WanImageToVideoPipeline = _FakePipeline  # type: ignore[attr-defined]
    utils = types.ModuleType("diffusers.utils")

    def export_to_video(frames: Any, path: str, fps: int = 16) -> None:
        Path(path).write_bytes(b"fake-mp4")

    utils.export_to_video = export_to_video  # type: ignore[attr-defined]
    for name, mod in (
        ("torch", torch),
        ("diffusers", diffusers),
        ("diffusers.utils", utils),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    _FakePipeline.last_kwargs = {}
    _FakePipeline.fail = False
    return _FakePipeline


def _png_b64() -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@pytest.mark.asyncio
async def test_text_to_video_generates_mp4(fake_diffusers):
    backend = LocalVideoBackend("fake-wan")
    result = await backend.generate(
        kind="text_to_video",
        model="wan-local",
        payload={"prompt": "a reveal", "duration": 5},
        timeout_seconds=60,
    )
    assert result["provider"] == "local-video"
    assert result["mime_type"] == "video/mp4"
    assert base64.b64decode(result["video_base64"]) == b"fake-mp4"
    assert fake_diffusers.last_kwargs["prompt"] == "a reveal"


@pytest.mark.asyncio
async def test_image_to_video_passes_decoded_image(fake_diffusers):
    backend = LocalVideoBackend("fake-wan")
    await backend.generate(
        kind="image_to_video",
        model="wan-local",
        payload={"prompt": "move", "duration": 3, "start_image": _png_b64()},
        timeout_seconds=60,
    )
    assert fake_diffusers.last_kwargs["image"].size == (8, 8)


@pytest.mark.asyncio
async def test_invalid_duration_and_missing_prompt_rejected(fake_diffusers):
    backend = LocalVideoBackend("fake-wan")
    with pytest.raises(InferenceError) as exc:
        await backend.generate(
            kind="text_to_video",
            model="wan-local",
            payload={"prompt": "x", "duration": 20},
            timeout_seconds=60,
        )
    assert exc.value.code == "INVALID_TASK_INPUT"
    with pytest.raises(InferenceError):
        await backend.generate(
            kind="text_to_video",
            model="wan-local",
            payload={"duration": 5},
            timeout_seconds=60,
        )
    with pytest.raises(InferenceError):
        await backend.generate(
            kind="image_to_video",
            model="wan-local",
            payload={"prompt": "x", "duration": 5},
            timeout_seconds=60,
        )


@pytest.mark.asyncio
async def test_health_requires_optional_deps(monkeypatch: pytest.MonkeyPatch):
    assert await LocalVideoBackend("fake-wan").health() is False  # deps absent here
    assert await LocalVideoBackend("").health() is False
