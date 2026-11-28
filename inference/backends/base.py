"""Typed protocol implemented by every inference provider adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class InferenceProvider(Protocol):
    """The capabilities the scheduler relies on.

    ``embeddings`` is optional: providers that do not implement it simply omit
    the method, and routing refuses embedding requests for their models.
    """

    name: str
    protocol: str

    async def chat(self, model: str, payload: dict[str, Any]) -> dict[str, Any]: ...

    def stream(self, model: str, payload: dict[str, Any]) -> AsyncIterator[str]: ...

    async def health(self) -> bool: ...

    async def available_models(self) -> list[str]: ...

    async def loaded_models(self) -> list[str]: ...

    async def close(self) -> None: ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    async def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]: ...
