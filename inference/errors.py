from __future__ import annotations

from collections.abc import Iterable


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


def safe_exc_text(exc: BaseException) -> str:
    """Redacted, length-capped exception text safe to surface to clients.

    Single implementation shared by api.py and scheduler.py (previously
    copy-pasted in both). Falls back to the exception class name if
    redaction itself fails.
    """
    try:
        from jarvis_core import redact_text

        return redact_text(str(exc))[:500]
    except Exception:
        return exc.__class__.__name__


def safe_text(
    text: str,
    secrets: Iterable[str] = (),
    *,
    limit: int | None = 500,
    replacement: str = "[redacted]",
) -> str:
    """Redact known secrets / credential shapes from backend-supplied text.

    Single implementation replacing the per-backend ``redact_secrets`` /
    ``_safe_text`` copies (which all truncated to 500 chars after redaction).
    The ``[redacted]`` replacement preserves the exact string backends
    previously emitted; ``limit=None`` disables truncation.
    """
    from jarvis_core import redact_text

    redacted = redact_text(text, secrets=secrets, replacement=replacement)
    return redacted[:limit] if limit is not None else redacted
