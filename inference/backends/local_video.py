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
    """Wan video generation: HTTP worker mode (preferred) or in-process.

    With ``base_url`` set, requests go to the standalone wan-server
    (scripts/wan_server.py) — the gateway container is far too small to
    host a Diffusers pipeline. Without it, the pipeline loads lazily in
    this process (only viable on a GPU host running the gateway itself).
    """

    name = "local-video"

    def __init__(
        self,
        model_id: str,
        timeout_seconds: float = 1800,
        *,
        base_url: str = "",
        api_key: str = "",
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key or ""
        self.timeout_seconds = timeout_seconds
        self._pipeline: Any = None
        self._pipeline_kind = ""
        self._lock = Lock()
        self._client: Any = None

    async def available_models(self) -> list[str]:
        # The route's public id is configured separately; expose the configured
        # model path and its basename so model-state refresh succeeds.
        if not self.model_id:
            return []
        return [self.model_id, self.model_id.rstrip("/").split("/")[-1]]

    async def loaded_models(self) -> list[str]:
        return await self.available_models()

    def _http_client(self) -> Any:
        import httpx

        if self._client is None or self._client.is_closed:
            headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
            self._client = httpx.AsyncClient(
                timeout=self.timeout_seconds + 30,
                trust_env=False,
                headers=headers,
            )
        return self._client

    async def health(self) -> bool:
        if self.base_url:
            try:
                client = self._http_client()
                resp = await client.get(f"{self.base_url}/health", timeout=5.0)
                return resp.status_code == 200
            except Exception:  # noqa: BLE001 - health probe boundary
                return False
        if not self.model_id:
            return False
        import importlib.util

        return all(importlib.util.find_spec(name) is not None for name in ("diffusers", "torch"))

    async def _generate_remote(
        self, *, kind: str, model: str, payload: dict[str, Any], timeout_seconds: float
    ) -> dict[str, Any]:
        import httpx

        timeout = min(timeout_seconds, self.timeout_seconds)
        try:
            client = self._http_client()
            resp = await client.post(
                f"{self.base_url}/generate",
                json={
                    "kind": kind,
                    "model": model,
                    "payload": payload,
                    "timeout_seconds": timeout,
                },
                timeout=timeout + 30,
            )
        except httpx.HTTPError as exc:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", "Wan worker unreachable", True, 503
            ) from exc
        if resp.status_code >= 400:
            try:
                body = resp.json()
                code = str(body.get("error") or "PROVIDER_ERROR")
                message = str(body.get("message") or "Wan worker failed")
            except ValueError:
                code, message = "PROVIDER_ERROR", "Wan worker failed"
            retryable = resp.status_code >= 500
            raise InferenceError(code, message, retryable, resp.status_code)
        return resp.json()

    async def close(self) -> None:
        self._pipeline = None
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _load_pipeline(self, image_to_video: bool) -> Any:
        kind = "i2v" if image_to_video else "t2v"
        if self._pipeline is not None and self._pipeline_kind == kind:
            return self._pipeline
        try:
            import torch  # type: ignore[import-not-found]
            from diffusers import (  # type: ignore[import-not-found]
                WanImageToVideoPipeline,
                WanPipeline,
            )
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
            from diffusers.utils import export_to_video  # type: ignore[import-not-found]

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
        if self.base_url:
            return await self._generate_remote(
                kind=kind, model=model, payload=payload, timeout_seconds=timeout_seconds
            )
        del model
        timeout = min(timeout_seconds, self.timeout_seconds)
        return await asyncio.wait_for(
            asyncio.to_thread(self._generate_locked, kind, payload, progress), timeout=timeout
        )

    def _generate_locked(self, kind: str, payload: dict[str, Any], progress=None) -> dict[str, Any]:
        with self._lock:
            return self._generate_sync(kind, payload, progress)
