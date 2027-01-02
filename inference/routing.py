"""Model-role and workload routing resolution.

Preserves legacy behavior by default:
- smaller -> default_model (or configured role/alias)
- coding  -> coding alias (or default_model)
- remote  -> explicit only (opt-in)

Workload defaults keep scheduled/background/sensitive workloads local-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from inference.config import settings
from inference.errors import InferenceError

POLICIES = {
    "local_only",
    "local_first",
    "free_first",
    "lowest_cost",
    "quality_first",
    "hosted_only",
    "premium_allowed",
    "automatic",
    "prefer_local",  # legacy alias
    "prefer_hosted",  # legacy alias
    "hybrid",  # legacy alias
}

# Local-first/legacy-compatible normalization.
_POLICY_ALIASES = {
    "prefer_local": "local_first",
    "prefer_hosted": "hosted_only",
    "hybrid": "automatic",
}

LOCAL_PROVIDER_TYPES = {
    "llamacpp",
    "ik_llamacpp",
    "ollama",
    "local",
    "sd",
    "tts",
    "whisper",
    "local_video",
}


def normalize_policy(policy: str | None) -> str:
    value = (policy or "local_first").strip().lower()
    value = _POLICY_ALIASES.get(value, value)
    if value not in POLICIES:
        raise InferenceError("INVALID_POLICY", f"Unsupported routing policy '{policy}'", False, 400)
    return _POLICY_ALIASES.get(value, value)


def is_local_provider_type(provider_type: str | None) -> bool:
    return (provider_type or "") in LOCAL_PROVIDER_TYPES


@dataclass(frozen=True)
class RoutingDecision:
    requested_model: str | None
    requested_role: str | None
    workload: str | None
    policy: str
    selected_model: str
    selected_provider: str | None
    reason: str
    local: bool | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested_model": self.requested_model,
            "requested_role": self.requested_role,
            "workload": self.workload,
            "policy": self.policy,
            "selected_model": self.selected_model,
            "selected_provider": self.selected_provider,
            "reason": self.reason,
            "local": self.local,
        }


def resolve_role_model(role: str | None) -> str | None:
    if not role:
        return None
    role = role.strip().lower()
    roles = settings.model_roles
    if role not in roles:
        raise InferenceError("INVALID_MODEL_ROLE", f"Unknown model role '{role}'", False, 400)
    return roles.get(role)


def resolve_workload(workload: str | None) -> dict[str, str]:
    if not workload:
        return {}
    defaults = settings.workload_defaults
    cfg = defaults.get(workload)
    if cfg is None:
        # Unknown workload: safe local default, do not guess hosted.
        return {"role": "smaller", "policy": "local_first"}
    return dict(cfg)


def resolve_model_for_request(
    *,
    model: str | None,
    role: str | None = None,
    workload: str | None = None,
    policy: str | None = None,
    profile: str | None = None,
) -> tuple[str | None, str, str | None, str | None]:
    """Return (model, policy, resolved_role, resolved_workload).

    Precedence: explicit model > explicit profile > explicit role > workload
    profile/role > None. A profile selects its configured gateway alias so
    swapping the backing model remains a gateway-only configuration change.
    Policy precedence: explicit policy > workload policy > local_first.
    """
    from inference.profiles import canonical_model_reference, resolve_profile

    workload_cfg = resolve_workload(workload)
    resolved_role = role or workload_cfg.get("role")
    resolved_policy = normalize_policy(policy or workload_cfg.get("policy") or "local_first")
    resolved_profile_name = profile or workload_cfg.get("profile")

    if resolved_profile_name:
        if resolve_profile(resolved_profile_name) is None:
            raise InferenceError(
                "INVALID_PROFILE",
                f"Unknown model profile '{resolved_profile_name}'",
                False,
                400,
            )

    if model:
        return (
            canonical_model_reference(model),
            resolved_policy,
            resolved_role,
            workload,
        )

    if resolved_profile_name:
        from inference.profiles import profile_model_reference

        selected_profile = resolve_profile(resolved_profile_name)
        assert selected_profile is not None
        return (
            profile_model_reference(selected_profile),
            resolved_policy,
            None,
            workload,
        )

    role_model = resolve_role_model(resolved_role) if resolved_role else None
    if role_model:
        return role_model, resolved_policy, resolved_role, workload
    if resolved_role:
        # Explicit role requested by caller -> fail clearly (no silent fallback).
        if role:
            raise InferenceError(
                "ROLE_UNCONFIGURED",
                f"Model role '{resolved_role}' is not configured",
                False,
                400,
            )
        # Workload implied a role that is not configured (e.g. remote not set).
        # Fall back to coding, then smaller/default, preserving local safety.
        if str(resolved_role).strip().lower() == "remote":
            fallback = resolve_role_model("coding") or settings.default_model
            return fallback, resolved_policy, "coding", workload
        fallback = settings.default_model
        return fallback, resolved_policy, "smaller", workload

    # No explicit model/role: keep legacy default behavior.
    return None, resolved_policy, resolved_role, workload


def resolve_profile_for_request(
    *,
    model: str | None = None,
    profile: str | None = None,
    workload: str | None = None,
):
    """Return the selected semantic profile, if any (see inference.profiles)."""
    from inference.profiles import resolve_profile_for_request as _resolve

    return _resolve(model=model, profile=profile, workload=workload)


def explain_provider_locality(provider_type: str | None) -> bool | None:
    if provider_type is None:
        return None
    return is_local_provider_type(provider_type)
