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
    """Core circuit breaker presenting the gateway's status() contract.

    Adds a trial token so a slow request that started an earlier half-open
    trial cannot abandon/succeed a newer trial admitted after the trial timeout.
    """

    def allow(self) -> None:
        with self._lock:
            had_new_trial = self._opened_at is not None and not self._trial_in_progress
            super().allow()
            if had_new_trial and self._trial_in_progress:
                self._trial_token = getattr(self, "_trial_token", 0) + 1

    def current_trial_token(self) -> int:
        with self._lock:
            if not self._trial_in_progress:
                return 0
            return int(getattr(self, "_trial_token", 0))

    def abandon_trial_if(self, token: int = 0) -> None:
        if not token:
            return
        with self._lock:
            if token is not True and int(getattr(self, "_trial_token", 0)) != int(token):
                return
            if self._trial_in_progress:
                self.abandon_trial()

    def resolve_success(self, token: int = 0) -> None:
        with self._lock:
            if (
                token is not True
                and token
                and (
                    not self._trial_in_progress
                    or int(getattr(self, "_trial_token", 0)) != int(token)
                )
            ):
                return
            self.success()

    def resolve_failure(self, token: int = 0) -> None:
        with self._lock:
            if (
                token is not True
                and token
                and (
                    not self._trial_in_progress
                    or int(getattr(self, "_trial_token", 0)) != int(token)
                )
            ):
                return
            self.failure()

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
