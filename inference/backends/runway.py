"""Runway asynchronous video generation adapter."""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote

import httpx

from inference.errors import InferenceError


class RunwayVideoBackend:
    name = "runway"

    def __init__(self, base_url: str, api_key: str | None, timeout_seconds: float = 120) -> None:
        self.base_url = (base_url or "https://api.dev.runwayml.com").rstrip("/")
        self.api_key = api_key or ""
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=min(20.0, timeout_seconds)),
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            trust_env=False,
        )

    async def health(self) -> bool:
        if not self.api_key:
            return False
        try:
            response = await self._client.get(self.base_url, timeout=3)
            return response.status_code < 500
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise InferenceError(
                "PROVIDER_UNAVAILABLE", "Runway API key is not configured", False, 503
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "X-Runway-Version": "2024-11-06",
            "Content-Type": "application/json",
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
        body = dict(payload)
        body["model"] = model
        if kind == "text_to_video":
            endpoint = "/v1/text_to_video"
            body["promptText"] = body.pop("prompt", body.get("promptText", ""))
        elif kind == "image_to_video":
            endpoint = "/v1/image_to_video"
            body["promptImage"] = body.pop("image_url", body.get("promptImage", ""))
            body["promptText"] = body.pop("prompt", body.get("promptText", ""))
        else:
            raise InferenceError(
                "CAPABILITY_UNSUPPORTED", f"Runway does not support {kind}", False, 400
            )
        try:
            response = await self._client.post(
                self.base_url + endpoint, json=body, headers=self._headers()
            )
            response.raise_for_status()
            created = response.json()
        except httpx.HTTPError as exc:
            raise InferenceError(
                "PROVIDER_ERROR", "Runway task submission failed", True, 502
            ) from exc
        task_id = created.get("id")
        if not task_id:
            raise InferenceError(
                "PROVIDER_ERROR", "Runway response did not contain a task id", True, 502
            )
        deadline = asyncio.get_running_loop().time() + max(1.0, timeout_seconds)
        try:
            while asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(5)
                try:
                    response = await self._client.get(
                        f"{self.base_url}/v1/tasks/{quote(str(task_id), safe='')}",
                        headers=self._headers(),
                    )
                    response.raise_for_status()
                    task = response.json()
                except httpx.HTTPError as exc:
                    raise InferenceError(
                        "PROVIDER_ERROR", "Runway task polling failed", True, 502
                    ) from exc
                status = str(task.get("status") or "").upper()
                if progress is not None:
                    progress(status.lower(), task)
                if status == "SUCCEEDED":
                    return {"provider": "runway", "provider_task_id": task_id, "output": task}
                if status in {"FAILED", "CANCELED", "CANCELLED"}:
                    raise InferenceError(
                        "PROVIDER_TASK_FAILED",
                        str(task.get("failure") or task.get("error") or "Runway generation failed"),
                        False,
                        502,
                    )
            raise InferenceError(
                "PROVIDER_TIMEOUT", "Runway generation exceeded the task deadline", True, 504
            )
        except asyncio.CancelledError:
            try:
                await self._client.delete(
                    f"{self.base_url}/v1/tasks/{quote(str(task_id), safe='')}",
                    headers=self._headers(),
                )
            except httpx.HTTPError:
                pass
            raise
        except InferenceError as exc:
            if exc.code == "PROVIDER_TIMEOUT":
                try:
                    await self._client.delete(
                        f"{self.base_url}/v1/tasks/{quote(str(task_id), safe='')}",
                        headers=self._headers(),
                    )
                except httpx.HTTPError:
                    pass
            raise
