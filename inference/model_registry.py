"""Read-only model discovery and metadata for registered and on-disk models."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from inference.config import settings
from inference.gguf import read_metadata
from inference.models import model_manager

SPLIT_SUFFIX = re.compile(r"^(?P<base>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})$")
QUANT = re.compile(r"(?i)(IQ[1-6]_[A-Z0-9_]+|Q[2-8]_[A-Z0-9_]+|F16|F32|BF16)")

# A short TTL avoids repeating a full rglob+stat on every status/metadata
# request while still noticing models added or removed during operation.
DISCOVERY_TTL_SECONDS = 2.0
_discovery_cache: dict[Path, tuple[float, list[DiscoveredModel]]] = {}


def invalidate_discovery_cache() -> None:
    _discovery_cache.clear()


@dataclass(frozen=True)
class DiscoveredModel:
    id: str
    path: str
    size_bytes: int
    shards: tuple[str, ...]
    metadata: dict[str, object]


def discover_gguf(directory: Path | None = None) -> list[DiscoveredModel]:
    root = (directory or settings.model_directory).expanduser()
    cached = _discovery_cache.get(root)
    now = time.monotonic()
    if cached is not None and now - cached[0] < DISCOVERY_TTL_SECONDS:
        return cached[1]
    if not root.is_dir():
        _discovery_cache[root] = (now, [])
        return []
    try:
        files = sorted(path for path in root.rglob("*.gguf") if path.is_file())
    except PermissionError:
        # An unreadable subdirectory must degrade discovery, not 500 every
        # registry/status endpoint.
        files = []
    grouped: dict[str, list[tuple[Path, int, int]]] = {}
    ordinary: list[Path] = []
    for path in files:
        match = SPLIT_SUFFIX.match(path.stem)
        if match:
            grouped.setdefault(match.group("base"), []).append(
                (path, int(match.group("index")), int(match.group("count")))
            )
        else:
            ordinary.append(path)
    entries: list[DiscoveredModel] = []
    for path in ordinary:
        entries.append(_entry(path, (path,)))
    for base, shards in grouped.items():
        shards.sort(key=lambda item: item[1])
        expected = shards[0][2]
        if len(shards) != expected or [item[1] for item in shards] != list(range(1, expected + 1)):
            continue
        paths = tuple(item[0] for item in shards)
        entries.append(_entry(paths[0], paths, model_id=base))
    discovered = sorted(entries, key=lambda model: model.id.casefold())
    _discovery_cache[root] = (now, discovered)
    return discovered


def _entry(first: Path, shards: tuple[Path, ...], model_id: str | None = None) -> DiscoveredModel:
    try:
        metadata = read_metadata(first)
    except (OSError, ValueError) as exc:
        metadata = {"metadata_error": str(exc)}
    try:
        size_bytes = sum(path.stat().st_size for path in shards)
    except OSError:
        size_bytes = 0
    return DiscoveredModel(
        id=model_id or first.stem,
        path=str(first),
        size_bytes=size_bytes,
        shards=tuple(str(path) for path in shards),
        metadata=metadata,
    )


def _recommended_context(context_capability: object, max_context_length: int) -> int:
    if context_capability in (None, ""):
        return max_context_length
    try:
        requested = int(str(context_capability))
    except (TypeError, ValueError):
        return max_context_length
    if requested <= 0:
        return max_context_length
    return min(requested, max_context_length)


def _estimated_memory_bytes(runtime_state: dict[str, object], model_id: str) -> int | None:
    estimated = runtime_state.get("estimated_memory_gib")
    if runtime_state.get("model_id") != model_id or estimated in (None, ""):
        return None
    try:
        return int(float(str(estimated)) * 1024**3)
    except (TypeError, ValueError):
        return None


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _match_discovered(
    discovered: list[DiscoveredModel], model_id: str, route: object | None
) -> DiscoveredModel | None:
    upstream = getattr(route, "upstream_model", None)
    candidates = [
        _normalized_name(value)
        for value in (
            model_id,
            upstream if isinstance(upstream, str) else "",
        )
        if value
    ]
    candidates = [candidate for candidate in candidates if candidate]
    for entry in discovered:
        names = [
            _normalized_name(entry.id),
            _normalized_name(Path(entry.path).name),
        ]
        for candidate in candidates:
            if any(name.startswith(candidate) or candidate in name for name in names):
                return entry
    return None


def model_details(model_id: str) -> dict[str, object] | None:
    from inference.llamacpp_runtime import runtime

    registered = model_id in settings.inference_models
    all_discovered = discover_gguf()
    discovered = {model.id: model for model in all_discovered}
    disk_model = discovered.get(model_id)
    route = settings.model_routes.get(model_id)
    if disk_model is None:
        disk_model = _match_discovered(all_discovered, model_id, route)
    configured_path = settings.llamacpp_model_map.get(model_id)
    if configured_path:
        path = Path(configured_path).expanduser()
        disk_model = next(
            (entry for entry in discover_gguf(path.parent) if Path(entry.path) == path),
            None,
        ) or _entry(path, (path,), model_id=model_id)
    is_runtime_model = bool(
        settings.llamacpp_model
        and (
            Path(settings.llamacpp_model).expanduser().stem == model_id
            or settings.llamacpp_alias == model_id
        )
    )
    if disk_model is None and is_runtime_model:
        path = Path(settings.llamacpp_model).expanduser()
        disk_model = next(
            (entry for entry in discover_gguf(path.parent) if Path(entry.path) == path),
            None,
        ) or _entry(path, (path,), model_id=model_id)
    if not registered and disk_model is None:
        return None
    model_state = model_manager.status()
    loaded_models_raw = model_state.get("loaded_models") or []
    available_models_raw = model_state.get("available_models") or []
    loaded_models = (
        [str(m) for m in loaded_models_raw] if isinstance(loaded_models_raw, list) else []
    )
    available_models = (
        [str(m) for m in available_models_raw] if isinstance(available_models_raw, list) else []
    )
    loaded = model_id in loaded_models
    available = model_id in available_models
    metadata = disk_model.metadata if disk_model else {}
    quant_match = QUANT.search(disk_model.path if disk_model else model_id)
    architecture = str(metadata.get("general.architecture") or "llama")
    context_capability = metadata.get(f"{architecture}.context_length")
    runtime_state = runtime.status()
    route_ctx = route.context_length if route is not None else None
    effective_context = (
        min(settings.max_context_length, route_ctx) if route_ctx else settings.max_context_length
    )
    from pathlib import Path as _Path

    return {
        "id": model_id,
        "display_name": str(metadata.get("general.name") or model_id),
        # Basename only: absolute host paths disclose the deployment layout
        # to any authenticated tenant.
        "path": _Path(disk_model.path).name if disk_model else None,
        "architecture": metadata.get("general.architecture"),
        "quantization": quant_match.group(0) if quant_match else None,
        "file_size_bytes": disk_model.size_bytes if disk_model else None,
        "split_shards": [_Path(s).name for s in disk_model.shards] if disk_model else [],
        "context_capability": context_capability,
        "effective_context_limit": effective_context,
        "recommended_context": _recommended_context(context_capability, effective_context),
        "backend": "llama.cpp" if settings.llamacpp_base_url else "ollama",
        "runtime_profile": "workstation" if settings.llamacpp_managed else "default",
        "runtime_cache": {
            "prompt_cache": settings.llamacpp_cache_prompt if settings.llamacpp_managed else None,
            "cache_ram_mib": settings.llamacpp_cache_ram_mib if settings.llamacpp_managed else None,
            "kv_cache_type_k": settings.llamacpp_cache_type_k or "f16"
            if settings.llamacpp_managed
            else None,
            "kv_cache_type_v": settings.llamacpp_cache_type_v or "f16"
            if settings.llamacpp_managed
            else None,
        },
        "estimated_memory_bytes": _estimated_memory_bytes(runtime_state, model_id),
        "default_max_output_tokens": settings.max_output_tokens,
        "enabled": registered,
        "discovered_on_disk": disk_model is not None,
        "registered": registered,
        "loaded": loaded,
        "available": available,
        "accepting_requests": registered and (loaded if settings.llamacpp_managed else available),
        "metadata": metadata,
    }


def registry_status() -> dict[str, object]:
    from pathlib import Path as _Path

    discovered = discover_gguf()
    registered = set(settings.inference_models)
    state = model_manager.status()
    loaded_raw = state.get("loaded_models") or []
    available_raw = state.get("available_models") or []
    loaded = {str(m) for m in loaded_raw} if isinstance(loaded_raw, list) else set()
    available = {str(m) for m in available_raw} if isinstance(available_raw, list) else set()
    discovered_rows: list[dict[str, object]] = []
    for item in discovered:
        row = asdict(item)
        # Never expose absolute host paths to authenticated clients.
        row["path"] = _Path(item.path).name
        row["shards"] = [_Path(shard).name for shard in item.shards]
        discovered_rows.append(row)
    return {
        "discovered_models": discovered_rows,
        "registered_models": sorted(registered),
        "loaded_models": sorted(loaded),
        "available_models": sorted(registered & available),
        "accepting_models": sorted(registered & loaded)
        if settings.llamacpp_managed
        else sorted(registered & available),
    }
