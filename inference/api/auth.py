from __future__ import annotations

import asyncio
import os

from fastapi import HTTPException, Request
from jarvis_core import (
    bearer_token,
    keys_equal,
)

# Protocol v1 is required by the pinned Core release; these aliases keep the
from inference.api._common import (
    INFERENCE_PROTOCOL_HEADER,
    INFERENCE_PROTOCOL_VERSION,
    parse_protocol_header,
)
from inference.api.quota import _enforce_tenant_quota
from inference.config import settings


async def _auth(value: str | None, request: Request | None = None) -> str | None:
    """Authenticate the caller; return the authenticated tenant id, if any.

    Accepts the shared global `INFERENCE_API_KEY`, the dedicated
    `INFERENCE_ADMIN_API_KEY`, or a per-tenant key from
    `INFERENCE_TENANT_API_KEYS`. Per-tenant authentication makes tenant
    attribution *verified*, not caller-asserted. Returns `None` for the shared,
    admin or insecure principals (no tenant binding).
    """
    tenant_keys = _tenant_keys()
    admin_key = (settings.admin_api_key or "").strip()
    if request is not None:
        request.state.tenant = None
        request.state.is_admin = False
        _check_protocol_header(request)
    if not settings.api_key and not tenant_keys and not admin_key:
        if settings.allow_insecure_no_auth:
            if request is not None:
                request.state.is_admin = True
            return None
        raise HTTPException(503, "Inference API authentication is not configured")
    # Reject non-ASCII tokens before constant-time compare: hmac.compare_digest
    # raises TypeError on non-ASCII strings, which would surface as HTTP 500.
    if value is not None and not value.isascii():
        raise HTTPException(
            401, "Invalid inference API key", headers={"WWW-Authenticate": "Bearer"}
        )
    try:
        shared = bool(settings.api_key) and keys_equal(value, settings.api_key)
    except TypeError:
        shared = False
    if shared:
        if request is not None:
            request.state.tenant = None
            request.state.is_admin = bool(settings.shared_key_is_admin)
        return None
    try:
        is_admin = bool(admin_key) and keys_equal(value, admin_key)
    except TypeError:
        is_admin = False
    if is_admin:
        if request is not None:
            request.state.tenant = None
            request.state.is_admin = True
        return None
    # per-tenant key match (constant-time over the map)
    for key, tenant in tenant_keys.items():
        try:
            if keys_equal(value, key):
                if request is not None:
                    request.state.tenant = tenant
                    request.state.is_admin = False
                # The shared SQLite store is optional and can block on its
                # busy timeout; keep that off the event loop.
                await asyncio.to_thread(_enforce_tenant_quota, request)
                return tenant
        except TypeError:
            continue
    raise HTTPException(401, "Invalid inference API key", headers={"WWW-Authenticate": "Bearer"})


def _setup_log_file_permissions() -> None:
    """Ensure gateway log files have 0600 permissions (owner-only read/write)."""
    # The gateway's primary log is jarvis_api.log; set permissions if it exists.
    for candidate in ("/tmp/jarvis_api.log", "jarvis_api.log", "/var/log/jarvis/api.log"):
        if os.path.exists(candidate) and not os.path.islink(candidate):
            try:
                os.chmod(candidate, 0o600)
            except OSError:
                pass
            continue


def _require_admin(request: Request | None) -> None:
    """Require the admin credential for privileged routes (RBAC).

    Admin access = shared global `INFERENCE_API_KEY` (when
    `INFERENCE_SHARED_KEY_ADMIN` is enabled), a separate
    `INFERENCE_ADMIN_API_KEY`, or explicit insecure mode. Non-admin tenant keys
    are rejected. The admin capability is separate from inference capability.
    """
    if (
        not (settings.admin_api_key or "").strip()
        and not settings.api_key
        and not _tenant_keys()
        and settings.allow_insecure_no_auth
    ):
        return  # fully insecure mode has no key separation at all
    if request is not None:
        state_admin = getattr(request.state, "is_admin", None)
        if state_admin is True:
            return
        if state_admin is False:
            raise HTTPException(
                403, "admin privileges required", headers={"WWW-Authenticate": "Bearer"}
            )
    # Fallback when called directly (or before state populated): inspect token.
    authorization = None
    if request is not None:
        authorization = request.headers.get("authorization")
    token = _bearer(authorization)
    try:
        if (
            settings.api_key
            and getattr(settings, "shared_key_is_admin", True)
            and keys_equal(token, settings.api_key)
        ):
            return
    except TypeError:
        pass
    admin_key = (settings.admin_api_key or "").strip()
    if admin_key:
        try:
            if keys_equal(token, admin_key):
                return
        except TypeError:
            pass
    raise HTTPException(403, "admin privileges required", headers={"WWW-Authenticate": "Bearer"})


def _tenant_keys() -> dict[str, str]:
    from inference.config import _parse_tenant_keys

    return _parse_tenant_keys(settings.tenant_api_keys_raw)


def _bearer(value: str | None) -> str | None:
    return bearer_token(value)


def _check_protocol_header(request: Request) -> None:
    raw = request.headers.get(INFERENCE_PROTOCOL_HEADER)
    if not raw or parse_protocol_header is None:
        return
    try:
        requested = parse_protocol_header(raw, header=INFERENCE_PROTOCOL_HEADER)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if requested is not None and requested != INFERENCE_PROTOCOL_VERSION:
        raise HTTPException(
            status_code=426,
            detail=f"Incompatible inference protocol {requested}; server supports {INFERENCE_PROTOCOL_VERSION}",
        )
