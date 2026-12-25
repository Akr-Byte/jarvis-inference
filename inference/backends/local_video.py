"""Optional local video generation backend using Diffusers video pipelines."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import os
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any

from inference.errors import InferenceError


def _decode_image(value: str) -> Any:
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional runtime
        raise InferenceError(
            "PROVIDER_UNAVAILABLE",
            "Install the video extra to enable local image-to-video generation",
            False,
            503,
        ) from exc
    encoded = value.split(",", 1)[1] if value.startswith("data:") else value
    try:
        data = base64.b64decode(encoded, validate=True)
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (ValueError, binascii.Error, OSError) as exc:
        raise InferenceError(
            "INVALID_TASK_INPUT", "start_image is not valid base64 image data", False, 400
        ) from exc


class LocalVideoBackend:
    """Run a local Wan-compatible Diffusers pipeline in the gateway process."""

    name = "local-video"

    def __init__(self, model_id: str, timeout_seconds: float = 1800) -> None:
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds
        self._pipeline: Any = None
        self._pipeline_kind = ""
        self._lock = Lock()

    async def health(self) -> bool:
        if not self.model_id:
            return False
        import importlib.util

        return all(importlib.util.find_spec(name) is not None for name in ("diffusers", "torch"))

    async def close(self) -> None:
        self._pipeline = None

    def _load_pipeline(self, image_to_video: bool) -> Any:
        kind = "i2v" if image_to_video else "t2v"
        if self._pipeline is not None and self._pipeline_kind == kind:
            return self._pipeline
        try:
            import torch
            from diffusers import WanImageToVideoPipeline, WanPipeline
        except ImportError as exc:  # pragma: no cover - optional runtime
            raise InferenceError(
                "PROVIDER_UNAVAILABLE",
                "Install the video extra to enable local video generation",
                False,
                503,
            ) from exc
        dtype = getattr(torch, os.getenv("INFERENCE_LOCAL_VIDEO_DTYPE", "bfloat16"), None)
        if dtype is None:
            raise InferenceError("CONFIGURATION_ERROR", "Unsupported local video dtype", False, 500)
        pipeline_class = WanImageToVideoPipeline if image_to_video else WanPipeline
        try:
            pipeline = pipeline_class.from_pretrained(self.model_id, torch_dtype=dtype)
            if os.getenv("INFERENCE_LOCAL_VIDEO_CPU_OFFLOAD", "true").lower() == "true":
                pipeline.enable_model_cpu_offload()
            else:
                default_device = "cuda" if torch.cuda.is_available() else "cpu"
                pipeline.to(os.getenv("INFERENCE_LOCAL_VIDEO_DEVICE", default_device))
        except Exception as exc:  # pragma: no cover - requires model/GPU
            raise InferenceError(
                "PROVIDER_UNAVAILABLE",
                "Local video model could not be loaded",
                not isinstance(exc, OSError),
                503,
            ) from exc
        self._pipeline = pipeline
        self._pipeline_kind = kind
        return pipeline

    def _generate_sync(self, kind: str, payload: dict[str, Any], progress=None) -> dict[str, Any]:
        image_value = payload.get("start_image") or payload.get("image_url")
        image_to_video = kind == "image_to_video" or bool(image_value)
        if image_to_video and not image_value:
            raise InferenceError(
                "INVALID_TASK_INPUT", "image_to_video requires start_image", False, 400
            )
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise InferenceError("INVALID_TASK_INPUT", "prompt is required", False, 400)
        settings = payload.get("settings") or {}
        duration = float(settings.get("duration") or payload.get("duration") or 5)
        fps = int(payload.get("fps") or 16)
        frames = int(payload.get("num_frames") or round(duration * fps) + 1)
        if not 3 <= duration <= 10 or frames < 1:
            raise InferenceError(
                "INVALID_TASK_INPUT", "local video duration must be 3-10 seconds", False, 400
            )
        pipeline = self._load_pipeline(image_to_video)
        kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": payload.get("negative_prompt") or "",
            "width": int(payload.get("width") or 832),
            "height": int(payload.get("height") or 480),
            "num_frames": frames,
            "num_inference_steps": int(payload.get("num_inference_steps") or 30),
            "guidance_scale": float(payload.get("guidance_scale") or 5.0),
        }
        if image_to_video:
            kwargs["image"] = _decode_image(str(image_value))
        if payload.get("seed") is not None:
            import torch

            kwargs["generator"] = torch.Generator(device="cpu").manual_seed(int(payload["seed"]))
        if progress:
            progress("processing", {"model": self.model_id})
        try:
            output = pipeline(**kwargs)
            frames_out = output.frames[0]
            from diffusers.utils import export_to_video

            with tempfile.TemporaryDirectory(prefix="jarvis-video-") as directory:
                output_path = Path(directory) / "output.mp4"
                export_to_video(frames_out, str(output_path), fps=fps)
                data = output_path.read_bytes()
        except InferenceError:
            raise
        except Exception as exc:  # pragma: no cover - requires model/GPU
            raise InferenceError(
                "PROVIDER_ERROR", "Local video generation failed", True, 502
            ) from exc
        if progress:
            progress("succeeded", {"model": self.model_id})
        return {
            "provider": self.name,
            "model": self.model_id,
            "video_base64": base64.b64encode(data).decode("ascii"),
            "mime_type": "video/mp4",
            "fps": fps,
            "duration_seconds": duration,
        }

    async def generate(
        self,
        *,
        kind: str,
        model: str,
        payload: dict[str, Any],
        timeout_seconds: float,
        progress=None,
    ) -> dict[str, Any]:
        del model
        timeout = min(timeout_seconds, self.timeout_seconds)
        return await asyncio.wait_for(
            asyncio.to_thread(self._generate_locked, kind, payload, progress), timeout=timeout
        )

    def _generate_locked(self, kind: str, payload: dict[str, Any], progress=None) -> dict[str, Any]:
        with self._lock:
            return self._generate_sync(kind, payload, progress)
