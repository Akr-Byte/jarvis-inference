"""Route resolution types and capability enforcement for the scheduler."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from inference.circuit import CircuitBreaker
from inference.errors import InferenceError
from inference.provider_config import ModelRoute


@dataclass
class ResolvedRoute:
    """A public model id resolved to one provider and upstream model."""

    model: str
    upstream_model: str
    provider: str
    backend: Any
    circuit: CircuitBreaker
    semaphore: asyncio.Semaphore | None = None
    cache_key: str | None = None
    protocol: str = "ollama"
    fallback: tuple[str, ...] = ()
    route: ModelRoute | None = None
    capabilities: tuple[str, ...] = ()

    def supports_capability(self, capability: str) -> bool:
        """Whether this resolved route advertises `capability`.

        Provider routes use the configured capability set; legacy
        single-provider routes are full-capability by construction.
        """
        if self.route is not None:
            return self.route.supports(capability)
        caps = self.capabilities
        return capability in caps


def _enforce_request_capabilities(route: ResolvedRoute, payload: dict[str, Any]) -> None:
    """Reject requests using capabilities the resolved route doesn't support."""
    if payload.get("tools"):
        _require_capability(route, "tools", "tools")
    rf = payload.get("response_format")
    if isinstance(rf, dict) and rf.get("type") in {"json_object", "json_schema"}:
        _require_capability(route, "structured_output", "response_format")
    if _has_image_content(payload.get("messages")):
        _require_capability(route, "vision", "image inputs")
    reasoning_requested = False
    if payload.get("think") is True or payload.get("enable_thinking") is True:
        reasoning_requested = True
    if payload.get("reasoning") not in (None, False, "", "off", "none"):
        reasoning_requested = True
    effort = payload.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip().lower() not in {"", "none"}:
        reasoning_requested = True
    if reasoning_requested:
        _require_capability(route, "reasoning", "reasoning controls")


def _has_image_content(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and (
                    part.get("type") in {"image", "image_url", "input_image"} or "image_url" in part
                ):
                    return True
                if isinstance(part, dict) and str(part.get("type", "")).lower().startswith("image"):
                    return True
    return False


def _require_capability(route: ResolvedRoute, capability: str, what: str) -> None:
    if not route.supports_capability(capability):
        raise InferenceError(
            "CAPABILITY_UNSUPPORTED",
            f"Model '{route.model}' does not support {capability} ({what})",
            False,
            400,
        )


_LEGACY_CAPABILITIES = (
    "chat",
    "streaming",
    "structured_output",
    "tools",
    "reasoning",
    "vision",
    "embeddings",
)
