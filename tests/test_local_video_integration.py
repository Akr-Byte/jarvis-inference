"""Opt-in real-pipeline smoke test for local Wan video generation.

Skipped unless JARVIS_LOCAL_VIDEO_SMOKE=1 and the .[video] extra is installed.
Uses tiny settings (9 frames, 2 steps) so even a CPU host finishes in minutes;
production quality requires a GPU and the defaults in LocalVideoBackend.
"""

from __future__ import annotations

import base64
import os

import pytest

from inference.backends.local_video import LocalVideoBackend

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_local_video_generates_real_mp4_when_enabled():
    if os.getenv("JARVIS_LOCAL_VIDEO_SMOKE") != "1":
        pytest.skip("set JARVIS_LOCAL_VIDEO_SMOKE=1 to run the real Wan smoke test")
    backend = LocalVideoBackend("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    assert await backend.health(), ".[video] extra (diffusers/torch) is not installed"
    result = await backend.generate(
        kind="text_to_video",
        model="wan-local",
        payload={
            "prompt": "a red cube rotating on a table",
            "duration": 3,
            "width": 256,
            "height": 256,
            "num_frames": 9,
            "num_inference_steps": 2,
            "guidance_scale": 1.0,
        },
        timeout_seconds=1700,
    )
    data = base64.b64decode(result["video_base64"])
    assert data[:4] in (b"\x00\x00\x00\x18", b"\x00\x00\x00\x20") or b"ftyp" in data[:16]
    assert result["mime_type"] == "video/mp4"
