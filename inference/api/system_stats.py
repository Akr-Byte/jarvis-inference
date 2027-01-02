"""Host/process system statistics for the dashboard System page.

JSON companion to the Prometheus ``/metrics`` surface: CPU/memory/process
(via psutil, already a gateway dependency), disk + network I/O rates
(delta between polls), best-effort CPU temperature, best-effort NVIDIA GPU
stats via ``nvidia-smi`` when present (null on CPU-only hosts), and llama.cpp
context fill from the backend's ``/slots`` endpoint. Every subsystem
degrades to nulls/[] rather than failing the whole payload.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import threading
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import Any

import httpx
import psutil
from fastapi import Header, Request

from inference.api._common import router
from inference.api.auth import _auth, _bearer
from inference.config import settings
from inference.resources import _cgroup_stats

_PROCESS = psutil.Process()
try:
    _PROCESS.cpu_percent(interval=None)  # prime the non-blocking delta
except Exception:
    pass
_STARTED_AT = time.time()

_PREV: dict | None = None
_PREV_LOCK = threading.Lock()
_SLOTS_CACHE: dict[str, dict] = {}
_SLOTS_TTL_SECONDS = 3.0
_STATS_CACHE: dict[str, object] = {"at": 0.0, "value": None}
_STATS_CACHE_TTL_SECONDS = 1.0
_STATS_CACHE_LOCK = threading.Lock()
_GPU_CACHE: dict[str, object] = {"at": 0.0, "value": None}
_GPU_CACHE_TTL_SECONDS = 5.0
_GPU_CACHE_LOCK = threading.Lock()


def _cpu_temp_c() -> float | None:
    try:
        sensors = psutil.sensors_temperatures()
    except Exception:
        return None
    if not sensors:
        return None
    for key in ("coretemp", "cpu_thermal", "k10temp", "acpitz"):
        entries = sensors.get(key) or []
        for entry in entries:
            if getattr(entry, "current", None) is not None:
                return float(entry.current)
    for entries in sensors.values():
        for entry in entries or []:
            if getattr(entry, "current", None) is not None:
                return float(entry.current)
    return None


def _parse_gpu_csv(line: str) -> dict | None:
    parts = [p.strip() for p in (line or "").split(",")]
    if len(parts) < 7:
        return None
    try:
        return {
            "name": parts[0],
            "utilization_pct": float(parts[1]),
            "memory_used_mb": float(parts[2]),
            "memory_total_mb": float(parts[3]),
            "temperature_c": float(parts[4]),
            "power_w": float(parts[5]),
            "power_limit_w": float(parts[6]),
            "sm_clock_mhz": None,
            "pcie_tx_mb_s": None,
            "pcie_rx_mb_s": None,
        }
    except ValueError:
        return None


def _gpu_stats_uncached() -> dict | None:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    query = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        out = subprocess.run(
            [binary, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    stats = _parse_gpu_csv(out.stdout.strip().splitlines()[0])
    if stats is None:
        return None
    # Optional enrichment: SM clock + PCIe throughput (driver-dependent).
    for field, key in (
        ("clocks.sm", "sm_clock_mhz"),
        ("pcie.link.tx.throughput", "pcie_tx_mb_s"),
        ("pcie.link.rx.throughput", "pcie_rx_mb_s"),
    ):
        try:
            extra = subprocess.run(
                [binary, f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if extra.returncode == 0 and extra.stdout.strip():
                value = float(extra.stdout.strip().splitlines()[0])
                # nvidia-smi PCIe throughput is reported in KB/s.
                stats[key] = round(value / 1024, 2) if "pcie" in key else value
        except Exception:
            pass
    return stats


def _gpu_stats() -> dict | None:
    now = time.monotonic()
    # Serialize refresh as well as reads to avoid concurrent nvidia-smi probes.
    with _GPU_CACHE_LOCK:
        now = time.monotonic()
        if float(str(_GPU_CACHE.get("at") or 0.0)) and (
            now - float(str(_GPU_CACHE["at"])) < _GPU_CACHE_TTL_SECONDS
        ):
            return _GPU_CACHE.get("value")  # type: ignore[return-value]
        value = _gpu_stats_uncached()
        _GPU_CACHE["at"] = time.monotonic()
        _GPU_CACHE["value"] = value
        return value


def _llama_base_url() -> str:
    return (getattr(settings, "llamacpp_url", "") or "").rstrip("/") or (
        f"http://{getattr(settings, 'llamacpp_host', '127.0.0.1')}:"
        f"{getattr(settings, 'llamacpp_port', 8081)}"
    )


def _slots_for_url(base_url: str) -> dict:
    """One backend's ``/slots`` payload (cached 3s per URL)."""
    now = time.monotonic()
    cached = _SLOTS_CACHE.get(base_url) or {}
    cached_at = cached.get("at") or 0.0
    if now - cached_at < _SLOTS_TTL_SECONDS and cached.get("value") is not None:
        return cached["value"]
    result: dict = {
        "available": False,
        "slots": [],
        "total_ctx": 0,
        "used_ctx": 0,
        "fill_pct": None,
    }
    try:
        resp = httpx.get(f"{base_url}/slots", timeout=2.0)
        resp.raise_for_status()
        raw = resp.json()
    except Exception:
        _SLOTS_CACHE[base_url] = {"at": now, "value": result}
        return result
    slots: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            try:
                n_ctx = int(entry.get("n_ctx") or 0)
                used = int(entry.get("n_prompt_tokens") or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            slots.append(
                {
                    "slot_id": entry.get("id"),
                    "n_ctx": n_ctx,
                    "used_tokens": used,
                    "fill_pct": round(used / n_ctx * 100, 2) if n_ctx else None,
                    "is_processing": bool(entry.get("is_processing")),
                }
            )
    total_ctx = sum(s["n_ctx"] for s in slots)
    used_ctx = sum(s["used_tokens"] for s in slots)
    result = {
        "available": True,
        "slots": slots,
        "total_ctx": total_ctx,
        "used_ctx": used_ctx,
        "fill_pct": round(used_ctx / total_ctx * 100, 2) if total_ctx else None,
    }
    _SLOTS_CACHE[base_url] = {"at": now, "value": result}
    return result


def _context_slots() -> dict:
    """Legacy single-server view (default llama URL), kept for compat."""
    return _slots_for_url(_llama_base_url())


def _provider_context_slots() -> list[dict]:
    """Per-provider backend slots with admission caps and effective limits.

    Three distinct numbers are conflated under "slots" in the UI:
    backend parallel capacity (llama.cpp `/slots` count), the provider's
    admission cap (`max_concurrency` in providers.yaml), and the gateway
    global semaphore. The effective concurrent-task ceiling for a
    provider is `min(admission cap, backend slots)` — e.g. the small
    automation model: 4 backend slots but cap 2 → effective 2, while the
    big coding model gets its raised parallel capacity.
    """
    try:
        from inference.scheduler import scheduler

        providers = scheduler.providers_status()
    except Exception:
        return []
    out: list[dict] = []
    for name, item in providers.items():
        if not isinstance(item, dict) or item.get("type") != "llamacpp":
            continue
        base_url = (item.get("base_url") or "").rstrip("/")
        if not base_url:
            continue
        ctx = _slots_for_url(base_url)
        slots = ctx["slots"]
        cap = item.get("max_concurrency")
        candidates = [v for v in (cap, len(slots) or None) if v]
        out.append(
            {
                "provider": name,
                "models": item.get("models") or [],
                "type": item.get("type"),
                "base_url": base_url,
                "max_concurrency": cap,
                "concurrency_limit": cap,
                "backend_slots": len(slots),
                "processing_count": sum(1 for s in slots if s["is_processing"]),
                "effective_limit": min(candidates) if candidates else None,
                "available": ctx["available"],
                "slots": slots,
                "total_ctx": ctx["total_ctx"],
                "used_ctx": ctx["used_ctx"],
                "fill_pct": ctx["fill_pct"],
            }
        )
    return out


def _rates(current: dict) -> dict:
    """Disk/network bytes-per-second since the previous poll (None first)."""
    global _PREV
    now = time.monotonic()
    with _PREV_LOCK:
        prev = _PREV
        _PREV = {"at": now, **current}
    if not prev:
        return {
            "disk_read_bps": None,
            "disk_write_bps": None,
            "net_rx_bps": None,
            "net_tx_bps": None,
        }
    dt = max(now - float(prev.get("at") or now), 0.001)

    def _bps(key: str) -> float | None:
        if current.get(key) is None or prev.get(key) is None:
            return None
        return round(max(0, int(current[key]) - int(prev[key])) / dt, 1)

    return {
        "disk_read_bps": _bps("disk_read_bytes"),
        "disk_write_bps": _bps("disk_write_bytes"),
        "net_rx_bps": _bps("net_rx_bytes"),
        "net_tx_bps": _bps("net_tx_bytes"),
    }


def _service_version() -> str:
    try:
        return package_version("jarvis-inference")
    except PackageNotFoundError:
        try:
            from inference import __version__

            return __version__
        except Exception:
            return "0.0.0.dev0"


def _collect_system_stats_uncached() -> dict:
    vm = psutil.virtual_memory()
    limit, current = _cgroup_stats()
    try:
        loadavg = [round(float(x), 2) for x in psutil.getloadavg()]
    except Exception:
        loadavg = []
    try:
        disk = psutil.disk_io_counters()
    except Exception:
        disk = None
    try:
        net = psutil.net_io_counters()
    except Exception:
        net = None
    counters = {
        "disk_read_bytes": int(disk.read_bytes) if disk else None,
        "disk_write_bytes": int(disk.write_bytes) if disk else None,
        "net_rx_bytes": int(net.bytes_recv) if net else None,
        "net_tx_bytes": int(net.bytes_sent) if net else None,
    }
    rates = _rates(counters)
    now = time.time()
    context_by_provider = _provider_context_slots()
    # Legacy single-server view: reuse provider context when it already covers
    # the default URL to avoid a duplicate /slots fetch.
    default_url = _llama_base_url()
    legacy_ctx = None
    for item in context_by_provider:
        if item.get("base_url") == default_url:
            legacy_ctx = {
                "available": item.get("available"),
                "slots": item.get("slots", []),
                "total_ctx": item.get("total_ctx", 0),
                "used_ctx": item.get("used_ctx", 0),
                "fill_pct": item.get("fill_pct"),
            }
            break
    if legacy_ctx is None:
        legacy_ctx = _context_slots()
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "service": {
            "name": "jarvis-inference",
            "version": _service_version(),
            "uptime_seconds": round(max(0.0, now - _STARTED_AT), 1),
            "started_at": datetime.fromtimestamp(_STARTED_AT, UTC).isoformat(),
            "pid": os.getpid(),
        },
        "cpu": {
            # Non-blocking delta (primed at import); avoids blocking a threadpool worker.
            "percent": round(float(psutil.cpu_percent(interval=None)), 1),
            "count": psutil.cpu_count(logical=True) or 1,
            "loadavg": loadavg,
            "temp_c": _cpu_temp_c(),
        },
        "memory": {
            "total_mb": round(vm.total / 1024**2, 1),
            "available_mb": round(vm.available / 1024**2, 1),
            "used_mb": round(vm.used / 1024**2, 1),
            "percent": round(float(vm.percent), 1),
            "container_limit_mb": round(limit / 1024**2, 1) if limit else None,
            "container_used_mb": round(current / 1024**2, 1) if current is not None else None,
        },
        "process": {
            "rss_mb": round(_PROCESS.memory_info().rss / 1024**2, 1),
            "cpu_percent": round(float(_PROCESS.cpu_percent(interval=None)), 1),
            "threads": _PROCESS.num_threads(),
        },
        "disk": {
            "read_bytes": counters["disk_read_bytes"],
            "write_bytes": counters["disk_write_bytes"],
            "read_count": int(disk.read_count) if disk else None,
            "write_count": int(disk.write_count) if disk else None,
            **{k: rates[k] for k in ("disk_read_bps", "disk_write_bps")},
        },
        "network": {
            "rx_bytes": counters["net_rx_bytes"],
            "tx_bytes": counters["net_tx_bytes"],
            "packets_recv": int(net.packets_recv) if net else None,
            "packets_sent": int(net.packets_sent) if net else None,
            **{k: rates[k] for k in ("net_rx_bps", "net_tx_bps")},
        },
        "gpu": _gpu_stats(),
        "context": legacy_ctx,
        "context_by_provider": context_by_provider,
    }


def collect_system_stats() -> dict:
    now = time.monotonic()
    with _STATS_CACHE_LOCK:
        cached = _STATS_CACHE.get("value")
        if (
            cached is not None
            and (now - float(str(_STATS_CACHE.get("at") or 0.0))) < _STATS_CACHE_TTL_SECONDS
        ):
            return cached  # type: ignore[return-value]
    value = _collect_system_stats_uncached()
    with _STATS_CACHE_LOCK:
        _STATS_CACHE["at"] = now
        _STATS_CACHE["value"] = value
    return value


@router.get("/v1/inference/system-stats")
async def system_stats(request: Request, authorization: str | None = Header(default=None)) -> dict:
    await _auth(_bearer(authorization), request)
    from inference.api.auth import _require_admin

    _require_admin(request)
    # psutil sampling, nvidia-smi probes and sync HTTP slot reads must never
    # stall the gateway's event loop (chat/stream traffic shares it).
    return await asyncio.to_thread(collect_system_stats)
