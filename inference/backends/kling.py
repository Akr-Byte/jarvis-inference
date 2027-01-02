"""Kling asynchronous video generation adapter (Kling document API)."""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote

import httpx

from inference.errors import InferenceError


class KlingVideoBackend:
    name = "kling"

    def __init__(self, base_url: str, api_key: str | None, timeout_seconds: float = 120) -> None:
        self.base_url = (base_url or "https://api-singapore.klingai.com").rstrip("/")
        self.api_key = api_key or ""
        self.timeout_seconds = timeout_seconds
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
                "PROVIDER_UNAVAILABLE", "Kling API key is not configured", False, 503
            )
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    async def cancel(self, task_id: str) -> bool:
        if not task_id:
            return False
        try:
            response = await self._client.post(
                self.base_url + f"/tasks/{quote(task_id, safe='.-')}/cancel",
                headers=self._headers(),
            )
            if response.status_code == 404:
                return False
            response.raise_for_status()
            data = response.json()
            return data.get("code", 0) in (0, None)
        except httpx.HTTPError:
            return False

    async def generate(
        self,
        *,
        kind: str,
        model: str,
        payload: dict[str, Any],
        timeout_seconds: float,
        progress=None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        if kind == "text_to_video":
            endpoint = f"/text-to-video/{quote(model, safe='.-')}"
            body = dict(payload)
        elif kind == "image_to_video":
            endpoint = f"/image-to-video/{quote(model, safe='.-')}"
            body = dict(payload)
        else:
            raise InferenceError(
                "CAPABILITY_UNSUPPORTED", f"Kling does not support {kind}", False, 400
            )
        try:
            response = await self._client.post(
                self.base_url + endpoint, json=body, headers=self._headers()
            )
            response.raise_for_status()
            submitted = response.json()
        except httpx.HTTPError as exc:
            raise InferenceError(
                "PROVIDER_ERROR", "Kling task submission failed", True, 502
            ) from exc
        if submitted.get("code", 0) not in (0, None):
            raise InferenceError(
                "PROVIDER_ERROR",
                str(submitted.get("message") or "Kling rejected task"),
                False,
                502,
            )
        task_id = (submitted.get("data") or {}).get("id")
        if not task_id:
            raise InferenceError(
                "PROVIDER_ERROR", "Kling response did not contain a task id", True, 502
            )
        if progress is not None:
            progress("submitted", {"provider_task_id": task_id})
        deadline = asyncio.get_running_loop().time() + max(1.0, timeout_seconds)
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(5)
            try:
                poll = await self._client.get(
                    self.base_url + "/tasks",
                    params={"task_ids": task_id},
                    headers=self._headers(),
                )
                poll.raise_for_status()
                envelope = poll.json()
            except httpx.HTTPError as exc:
                raise InferenceError(
                    "PROVIDER_ERROR", "Kling task polling failed", True, 502
                ) from exc
            if envelope.get("code", 0) not in (0, None):
                raise InferenceError(
                    "PROVIDER_ERROR",
                    str(envelope.get("message") or "Kling polling error"),
                    True,
                    502,
                )
            rows = envelope.get("data") or []
            row = rows[0] if rows else {}
            status = str(row.get("status") or "").lower()
            if progress is not None:
                progress(status, row)
            if status == "succeeded":
                return {"provider": "kling", "provider_task_id": task_id, "output": row}
            if status in {"failed", "error"}:
                raise InferenceError(
                    "PROVIDER_TASK_FAILED",
                    str(row.get("message") or "Kling generation failed"),
                    False,
                    502,
                )
            if status in {"cancelled", "canceled"}:
                raise InferenceError(
                    "TASK_CANCELLED",
                    "Kling generation was cancelled upstream",
                    False,
                    409,
                )
        await self.cancel(task_id)
        raise InferenceError(
            "PROVIDER_TIMEOUT", "Kling generation exceeded the task deadline", True, 504
        )
