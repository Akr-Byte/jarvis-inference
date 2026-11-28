from __future__ import annotations


class InferenceError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
        status_code: int = 503,
        *,
        safe_to_retry: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        # True only when the backend definitely did not start generation.
        # Fallback routing must never replay an ambiguous generation request.
        self.safe_to_retry = safe_to_retry
