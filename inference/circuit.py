"""Gateway circuit breaker: Core implementation + gateway status shape.

The algorithm (single-trial half-open probing, trial timeout, abandon)
lives in jarvis_core.resilience.CircuitBreaker (promoted in Core 0.21.0
from this module's original implementation). This adapter keeps the
gateway-facing API surface used by the scheduler/registry: positional
``(failure_threshold, recovery_seconds, trial_timeout)`` construction,
``allow/success/failure/abandon_trial``, and the ``status()`` dict.
"""

from __future__ import annotations

from jarvis_core.resilience import CircuitBreaker as _CoreCircuitBreaker
from jarvis_core.resilience import CircuitOpenError, CircuitState

__all__ = ["CircuitBreaker", "CircuitOpenError", "CircuitState"]


class CircuitBreaker(_CoreCircuitBreaker):
    """Core circuit breaker presenting the gateway's status() contract."""

    def status(self) -> dict[str, object]:
        # Core fields are module-private by convention; this adapter is the
        # one sanctioned reader so the gateway status shape stays exact:
        # state is "open" whenever a cooldown/trial is in flight.
        with self._lock:
            return {
                "state": "open" if self._opened_at is not None else "closed",
                "failures": self._failures,
                "half_open": self._trial_in_progress,
                "opened_at": self._opened_at,
            }
