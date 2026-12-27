"""Process-local weighted admission shared by scheduler and task workers."""

from __future__ import annotations

import asyncio
import threading
from weakref import WeakKeyDictionary


class WeightedAdmission:
    """A fair, cancellation-safe weighted semaphore for one event loop."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("admission capacity must be positive")
        self.capacity = capacity
        self._semaphore = asyncio.Semaphore(capacity)
        self._gate = asyncio.Lock()
        self._used = 0

    @property
    def used(self) -> int:
        return self._used

    async def acquire(self, weight: int = 1, *, timeout: float | None = None) -> int:
        weight = min(max(1, weight), self.capacity)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        if deadline is None:
            await self._gate.acquire()
        else:
            await asyncio.wait_for(
                self._gate.acquire(), timeout=max(0.0, deadline - loop.time())
            )
        acquired = 0
        try:
            while acquired < weight:
                remaining = None if deadline is None else deadline - loop.time()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError
                if remaining is None:
                    await self._semaphore.acquire()
                else:
                    await asyncio.wait_for(self._semaphore.acquire(), timeout=remaining)
                acquired += 1
            self._used += weight
            return weight
        except BaseException:
            for _ in range(acquired):
                self._semaphore.release()
            raise
        finally:
            self._gate.release()

    def release(self, weight: int = 1) -> None:
        weight = min(max(1, weight), self.capacity)
        if weight > self._used:
            raise RuntimeError("weighted admission released more capacity than was acquired")
        self._used -= weight
        for _ in range(weight):
            self._semaphore.release()


_controllers: WeakKeyDictionary[asyncio.AbstractEventLoop, WeightedAdmission] = WeakKeyDictionary()
_controllers_lock = threading.Lock()


def get_local_admission_controller(capacity: int) -> WeightedAdmission:
    """Return the shared weighted controller for the current application loop."""
    loop = asyncio.get_running_loop()
    with _controllers_lock:
        controller = _controllers.get(loop)
        if controller is None or (controller.capacity != capacity and controller.used == 0):
            controller = WeightedAdmission(capacity)
            _controllers[loop] = controller
        return controller
