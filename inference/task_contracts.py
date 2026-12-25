"""Stable task and job contracts shared by AKRBYTE products.

These models deliberately describe intent rather than a vendor request format.
Provider adapters translate them to llama.cpp, image/audio services, or hosted
provider APIs. The contracts are additive and do not change existing OpenAI
compatible endpoints.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

TaskKind = Literal[
    "chat",
    "embedding",
    "vision",
    "image_generation",
    "image_editing",
    "video_generation",
    "image_to_video",
    "text_to_video",
    "audio_speech",
    "audio_transcription",
    "ocr",
    "reranking",
    "batch",
]
TaskStatus = Literal[
    "queued",
    "routing",
    "running",
    "succeeded",
    "failed",
    "cancelled",
]
ExecutionPolicy = Literal[
    "local_only",
    "local_first",
    "free_first",
    "lowest_cost",
    "quality_first",
    "hosted_only",
    "premium_allowed",
    "automatic",
    "prefer_local",
    "prefer_hosted",
    "hybrid",
]


class TaskConstraints(BaseModel):
    """Execution constraints applied before provider admission."""

    model_config = ConfigDict(extra="forbid")

    policy: ExecutionPolicy = "prefer_local"
    max_cost_usd: float | None = Field(default=None, ge=0)
    max_latency_seconds: float | None = Field(default=None, gt=0)
    max_memory_gib: float | None = Field(default=None, gt=0)
    max_cpu_percent: float | None = Field(default=None, ge=1, le=100)
    allow_fallback: bool = True


class TaskRequest(BaseModel):
    """Vendor-neutral request accepted by a future unified task endpoint."""

    model_config = ConfigDict(extra="forbid")

    kind: TaskKind
    model: str | None = None
    model_role: Literal["smaller", "coding", "remote"] | None = None
    workload: str | None = None
    input: dict[str, Any]
    constraints: TaskConstraints = Field(default_factory=TaskConstraints)
    callback_url: str | None = None
    idempotency_key: str | None = Field(default=None, max_length=128)
    metadata: dict[str, str] = Field(default_factory=dict)


class TaskUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    input_images: int = 0
    output_images: int = 0
    audio_seconds: float = 0
    video_seconds: float = 0
    estimated_cost_usd: float | None = None
    billed_cost_usd: float | None = None


class TaskJob(BaseModel):
    """Stable asynchronous job representation returned to product clients."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: f"job_{uuid4().hex}")
    object: Literal["inference.task"] = "inference.task"
    kind: TaskKind
    status: TaskStatus = "queued"
    model: str | None = None
    provider: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None
    progress: float = Field(default=0, ge=0, le=1)
    usage: TaskUsage = Field(default_factory=TaskUsage)
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
