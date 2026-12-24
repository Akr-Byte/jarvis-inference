"""Asynchronous, persistent task execution shared by all AKRBYTE products.

The manager owns job state and lifecycle. Modality adapters are registered at
startup; the built-in adapters cover chat, vision, embeddings and the existing
local SD/TTS/Whisper services. Provider-specific adapters can be registered
without changing the public task API.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import httpx

from inference.config import settings
from inference.errors import InferenceError
from inference.scheduler import scheduler
from inference.task_contracts import TaskJob, TaskRequest

logger = logging.getLogger(__name__)
TaskAdapter = Callable[[TaskRequest, str, str | None], Awaitable[dict[str, Any]]]
_TERMINAL = {"succeeded", "failed", "cancelled"}
_MEMORY: dict[str, dict[str, Any]] = {}\n_INPUTS: dict[str, dict[str, Any]] = {}
_ADAPTERS: dict[str, TaskAdapter] = {}


def register_task_adapter(kind: str, adapter: TaskAdapter) -> None:
    """Register an async modality adapter. Registration is deterministic by kind."""
    _ADAPTERS[kind] = adapter


def _store():
    try:
        from inference.shared_store import get_shared_store
        return get_shared_store()
    except Exception:
        return None


def _key(job_id: str) -> str:
    return f"inference_task:{job_id}"


def _save(job: TaskJob) -> None:
    value = job.model_dump(mode="json")
    _MEMORY[job.id] = value
    store = _store()
    if store is not None:
        store.kv_set(_key(job.id), value)
    if job.metadata.get("idempotency_key"):
        _MEMORY[f"idempotency:{job.metadata['tenant'] or 'shared'}:{job.metadata['idempotency_key']}"] = {"id": job.id}


def _load(job_id: str) -> TaskJob | None:
    value = _MEMORY.get(job_id)
    if value is None:
        store = _store()
        value = store.kv_get(_key(job_id)) if store is not None else None
    if not isinstance(value, dict):
        return None
    return TaskJob.model_validate(value)


class TaskManager:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=max(1, settings.max_queue_size))
        self._worker: asyncio.Task | None = None
        self._running: dict[str, asyncio.Task] = {}
        self._cancelled: set[str] = set()
        self._closed = False

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._closed = False
            self._worker = asyncio.create_task(self._work(), name="inference-task-worker")

    async def close(self) -> None:
        self._closed = True
        for task in tuple(self._running.values()):
            task.cancel()
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    def submit(self, request: TaskRequest, tenant: str | None, source: str) -> TaskJob:
        if self._closed:
            raise InferenceError("TASK_SERVICE_UNAVAILABLE", "Task worker is shutting down", True, 503)
        if request.idempotency_key:
            key = f"idempotency:{tenant or 'shared'}:{request.idempotency_key}"
            previous = _MEMORY.get(key)
            store = _store()
            previous = previous or (store.kv_get(key) if store is not None else None)
            if isinstance(previous, dict) and previous.get("id"):
                existing = self.get(previous["id"], tenant)
                if existing is not None:
                    return existing
        if self._queue.full():
            raise InferenceError("TASK_QUEUE_FULL", "Task queue is full", True, 429)
        job = TaskJob(
            kind=request.kind,
            model=request.model,
            metadata={**request.metadata, "tenant": tenant or "", "source": source,
                      "idempotency_key": request.idempotency_key or ""},
        )
        _save(job)
        if request.idempotency_key:
            value = {"id": job.id}
            _MEMORY[f"idempotency:{tenant or 'shared'}:{request.idempotency_key}"] = value
            store = _store()
            if store is not None:
                store.kv_set(f"idempotency:{tenant or 'shared'}:{request.idempotency_key}", value)
        self._queue.put_nowait(job.id)
        return job

    def get(self, job_id: str, tenant: str | None) -> TaskJob | None:
        job = _load(job_id)
        if job is None:
            return None
        owner = job.metadata.get("tenant") or None
        if tenant is not None and owner != tenant:
            return None
        return job

    def update_progress(self, job_id: str, status: str, detail: dict[str, Any]) -> None:\n        job = _load(job_id)\n        if job is None or job.status in _TERMINAL:\n            return\n        normalized = status.lower()\n        job.progress = 0.5 if normalized == "processing" else max(job.progress, 0.1)\n        if detail.get("usage"):\n            job.usage = job.usage.model_validate(detail["usage"])\n        _save(job)\n\n    def cancel(self, job_id: str, tenant: str | None) -> TaskJob | None:
        job = self.get(job_id, tenant)
        if job is None:
            return None
        if job.status in _TERMINAL:
            return job
        self._cancelled.add(job_id)
        task = self._running.get(job_id)
        if task is not None:
            task.cancel()
        else:
            job.status = "cancelled"
            job.completed_at = datetime.now(UTC)
            _save(job)
        return _load(job_id)

    async def _work(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                if job_id in self._cancelled:
                    continue
                job = _load(job_id)
                if job is None or job.status != "queued":
                    continue
                task = asyncio.create_task(self._execute(job), name=f"task-{job_id}")
                self._running[job_id] = task
                try:
                    await task
                except asyncio.CancelledError:
                    current = _load(job_id)
                    if current and current.status not in _TERMINAL:
                        current.status = "cancelled"
                        current.completed_at = datetime.now(UTC)
                        _save(current)
                finally:
                    self._running.pop(job_id, None)
            finally:
                self._queue.task_done()

    async def _execute(self, job: TaskJob) -> None:
        job.status = "routing"
        job.started_at = datetime.now(UTC)
        _save(job)
        request_data = job.metadata.get("_request")
        # Request payload is stored separately so public job metadata never
        # leaks prompt data; persistent job state contains the execution input.
        store = _store()
        persisted = store.kv_get(f"inference_task_input:{job.id}") if store is not None else None
        request = TaskRequest.model_validate(persisted or request_data or {})
        adapter = _ADAPTERS.get(request.kind)
        if adapter is None:
            job.status = "failed"
            job.error = {"code": "CAPABILITY_UNSUPPORTED", "message": f"No adapter registered for {request.kind}"}
            job.completed_at = datetime.now(UTC)
            _save(job)
            return
        try:
            job.status = "running"
            _save(job)
            result = await adapter(request, job.id, job.metadata.get("tenant") or None)
            job.result = result
            job.progress = 1
            job.status = "succeeded"
            job.completed_at = datetime.now(UTC)
            _save(job)
        except asyncio.CancelledError:
            raise
        except InferenceError as exc:
            job.status = "failed"
            job.error = {"code": exc.code, "message": exc.message, "retryable": exc.retryable}
            job.completed_at = datetime.now(UTC)
            _save(job)
        except Exception as exc:
            logger.exception("task execution failed: %s", job.id)
            job.status = "failed"
            job.error = {"code": "TASK_EXECUTION_FAILED", "message": type(exc).__name__}
            job.completed_at = datetime.now(UTC)
            _save(job)


async def _chat_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    payload = dict(request.input)
    payload["model"] = request.model or payload.get("model") or settings.default_model
    if request.kind == "vision":
        payload.setdefault("stream", False)
    return await scheduler.chat(payload, request_id=job_id, tenant=tenant, source="unified-task", allow_fallback=request.constraints.allow_fallback and request.constraints.policy not in {"local_only", "hosted_only"})


async def _embedding_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    texts = request.input.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not all(isinstance(item, str) for item in texts):
        raise InferenceError("INVALID_TASK_INPUT", "embedding input must be a string or list of strings", False, 400)
    model = request.model or settings.embedding_model
    vectors = await scheduler.embeddings(model, texts, request_id=job_id, source="unified-task")
    return {"object": "list", "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)], "model": model}


async def _http_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    kind = request.kind
    if kind in {"image_generation", "image_editing"}:
        base = settings.sd_server_url
        path = "/sdapi/v1/img2img" if kind == "image_editing" else "/sdapi/v1/txt2img"
        payload = request.input
        api_key = settings.sd_server_api_key
    elif kind == "audio_speech":
        base = settings.tts_server_url
        path = "/v1/audio/speech"
        payload = request.input
        api_key = settings.tts_server_api_key
    else:
        raise InferenceError("CAPABILITY_UNSUPPORTED", f"No configured service adapter for {kind}", False, 400)
    model = request.model or ("image" if kind == "image_generation" else "speech")
    scheduler.validate_service_capability(model, "image_editing" if kind == "image_editing" else ("image_generation" if kind == "image_generation" else "audio_speech"))
    async with scheduler.admit_service_task(model=model, request_id=job_id, kind=kind, tenant=tenant, source="unified-task"):
        async with httpx.AsyncClient(timeout=settings.sd_timeout_seconds if kind == "image_generation" else settings.tts_timeout_seconds, trust_env=False) as client:
            response = await client.post(f"{base}{path}", json=payload, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    if response.status_code >= 400:
        raise InferenceError("UPSTREAM_ERROR", f"{kind} provider returned HTTP {response.status_code}", True, 502)
    content_type = response.headers.get("content-type", "")
    if "json" in content_type:
        return response.json()
    return {"content_type": content_type, "data_base64": base64.b64encode(response.content).decode("ascii")}


async def _transcription_adapter(request: TaskRequest, job_id: str, tenant: str | None) -> dict[str, Any]:
    encoded = request.input.get("audio_base64")
    if not isinstance(encoded, str):
        raise InferenceError("INVALID_TASK_INPUT", "audio_base64 is required for transcription", False, 400)
    try:
        audio = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise InferenceError("INVALID_TASK_INPUT", "audio_base64 is invalid", False, 400) from exc
    model = request.model or "transcription"
    scheduler.validate_service_capability(model, "audio_transcription")
    async with scheduler.admit_service_task(model=model, request_id=job_id, kind="audio_transcription", tenant=tenant, source="unified-task"):
        async with httpx.AsyncClient(timeout=settings.whisper_timeout_seconds, trust_env=False) as client:
            response = await client.post(f"{settings.whisper_server_url}/v1/audio/transcriptions", files={"file": ("audio.bin", audio, "application/octet-stream")}, data={"model": model}, headers={"Authorization": f"Bearer {settings.whisper_server_api_key}"} if settings.whisper_server_api_key else {})
    if response.status_code >= 400:
        raise InferenceError("UPSTREAM_ERROR", f"transcription provider returned HTTP {response.status_code}", True, 502)
    return response.json()


task_manager = TaskManager()
register_task_adapter("chat", _chat_adapter)
register_task_adapter("vision", _chat_adapter)
register_task_adapter("embedding", _embedding_adapter)
register_task_adapter("image_generation", _http_adapter)
register_task_adapter("image_editing", _http_adapter)
register_task_adapter("audio_speech", _http_adapter)
register_task_adapter("audio_transcription", _transcription_adapter)\nregister_task_adapter("video_generation", _kling_adapter)\nregister_task_adapter("text_to_video", _kling_adapter)\nregister_task_adapter("image_to_video", _kling_adapter)
register_task_adapter("ocr", _ocr_adapter)
register_task_adapter("reranking", _rerank_adapter)
register_task_adapter("batch", _batch_adapter)
