"""HTTP API routes, split by surface (single shared router).

Public re-exports preserve the historical ``inference.api`` surface used
by main.py and the test suite.
"""

import importlib as _importlib

from jarvis_core import safe_traceparent

from inference.api._common import (
    ACTOR_ID_HEADER,
    CORRELATION_ID_HEADER,
    INFERENCE_PROTOCOL_HEADER,
    INFERENCE_PROTOCOL_VERSION,
    REQUEST_ID_HEADER,
    TENANT_ID_HEADER,
    TRACE_PARENT_HEADER,
    UNSUPPORTED_CHAT_PARAMS,
    parse_protocol_header,
    router,
)
from inference.api.auth import _auth, _setup_log_file_permissions
from inference.api.quota import (
    _TENANT_REQUEST_COUNTS,
    _TENANT_REQUEST_WINDOWS,
    _enforce_tenant_quota,
    _memory_rolling_request,
    _shared_store,
    _tenant_quota_period_seconds,
    _tenant_request_quota,
    _tenant_token_quota,
    _tenant_token_usage,
    _token_quota_retry_after,
)
from inference.api.streaming import _accepts_kwarg
from inference.config import settings
from inference.runs import get_run, list_runs
from inference.scheduler import scheduler

# Route registration order must match the pre-split module (health,
# embeddings, models, metrics, chat); importlib sequencing is immune to
# import sorting.
for _route_module in (
    "health",
    "embeddings",
    "models",
    "metrics",
    "chat",
    "images",
    "ocr",
    "audio",
    "tasks",
    "finance",
    "system_stats",
):
    _importlib.import_module(f"inference.api.{_route_module}")
del _importlib, _route_module

__all__ = [
    "ACTOR_ID_HEADER",
    "CORRELATION_ID_HEADER",
    "INFERENCE_PROTOCOL_HEADER",
    "INFERENCE_PROTOCOL_VERSION",
    "REQUEST_ID_HEADER",
    "TENANT_ID_HEADER",
    "TRACE_PARENT_HEADER",
    "UNSUPPORTED_CHAT_PARAMS",
    "_TENANT_REQUEST_COUNTS",
    "_TENANT_REQUEST_WINDOWS",
    "_accepts_kwarg",
    "_auth",
    "_enforce_tenant_quota",
    "_memory_rolling_request",
    "_setup_log_file_permissions",
    "_shared_store",
    "_tenant_quota_period_seconds",
    "_tenant_request_quota",
    "_tenant_token_quota",
    "_tenant_token_usage",
    "_token_quota_retry_after",
    "get_run",
    "list_runs",
    "parse_protocol_header",
    "router",
    "scheduler",
    "settings",
    "safe_traceparent",
]
