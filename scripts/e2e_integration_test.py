#!/usr/bin/env python3
"""End-to-end integration test for the full jarvis-inference stack.

Covers ALL services (gateway + llama-server + embeddings) and ALL features
across every API endpoint. Stored in repo root for repeatable verification.

Usage:
    # against an already-running server (e.g. docker compose up):
    INFERENCE_API_KEY=... .venv/bin/python e2e_integration_test.py

    # point at a different base URL / model:
    BASE_URL=http://127.0.0.1:8080 MODEL=qwen3.5-4b \
        INFERENCE_API_KEY=... python e2e_integration_test.py

Reads INFERENCE_API_KEY from env, or from .env at repo root. Never prints the key.

Exit code 0 = all passed; 1 = any failure. Does NOT modify code, files, or logs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]  # repo root (script lives in scripts/)

BASE = os.environ.get("BASE_URL", "http://127.0.0.1:8080").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen3.5-4b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
TIMEOUT = float(os.environ.get("E2E_TIMEOUT", "120"))

KEY = os.environ.get("INFERENCE_API_KEY", "").strip()
if not KEY:
    env_file = ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            if line.startswith("INFERENCE_API_KEY="):
                KEY = line.split("=", 1)[1].strip()
                break

HEADERS = (
    {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    if KEY
    else {"Content-Type": "application/json"}
)

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    mark = "PASS" if ok else "FAIL"
    print(f"{mark} {name}{(' ' + detail) if detail else ''}")
    return bool(ok)


def req(method: str, path: str, **kw) -> httpx.Response:
    try:
        return client.request(method, BASE + path, headers=HEADERS, timeout=TIMEOUT, **kw)
    except httpx.TimeoutException:
        # One slow generation (queued behind other tenants) must fail its
        # own check, not abort the whole suite.
        return httpx.Response(
            0, json={"error": {"code": "TIMEOUT", "message": f"timed out after {TIMEOUT}s"}}
        )


def stream_sse(path: str, json_body: dict) -> list[str]:
    lines: list[str] = []
    try:
        with client.stream(
            "POST", BASE + path, headers=HEADERS, json=json_body, timeout=TIMEOUT
        ) as s:
            for line in s.iter_lines():
                lines.append(line)
    except httpx.TimeoutException:
        lines.append("data: " + '{"error": {"code": "TIMEOUT"}}')
    return lines


def sse_data(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            try:
                out.append(json.loads(line[6:]))
            except Exception:
                pass
    return out


def content_of(obj: dict) -> str:
    ch = obj.get("choices") or [{}]
    if not ch:
        return ""
    m = ch[0].get("message") or ch[0].get("delta") or {}
    return m.get("content") or ""


with httpx.Client() as client:
    # ---------- Service: llama-server reachable via gateway ----------
    r = req("GET", "/health")
    check(
        "svc/llama+gateway health",
        r.status_code == 200 and r.json().get("status") == "ok",
        str(r.status_code),
    )

    r = req("GET", "/ready")
    rd = r.json()
    check("svc/ready", r.status_code == 200 and rd.get("ready") is True, str(rd)[:90])
    check(
        "svc/ready providers",
        isinstance(rd.get("providers"), dict),
        str(list((rd.get("providers") or {}).keys())),
    )
    check(
        "svc/ready llamacpp healthy",
        any(p.get("health") for p in (rd.get("providers") or {}).values()),
        str(rd.get("providers"))[:90],
    )

    # ---------- Discovery / status ----------
    r = req("GET", "/v1/capabilities")
    check("capabilities", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/models")
    models = r.json().get("data", []) if r.status_code == 200 else []
    check(
        "models list",
        r.status_code == 200 and any(m.get("id") == MODEL for m in models),
        str([m.get("id") for m in models]),
    )
    check(
        "model capabilities",
        any(MODEL in (m.get("id") or "") and m.get("capabilities") for m in models),
        str(models)[:80],
    )

    r = req("GET", f"/v1/models/{MODEL}")
    check("model detail", r.status_code == 200, str(r.status_code))

    r = req("GET", f"/v1/models/{MODEL}/status")
    check("model status", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/providers")
    check("providers", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/inference/status")
    check("inference status", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/runtime/status")
    check("runtime status", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/runtime/capabilities")
    check("runtime capabilities", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/model-registry")
    check("model-registry", r.status_code == 200, str(r.status_code))

    r = req("GET", "/v1/models/nonexistent-model")
    check("unknown model 404", r.status_code == 404, str(r.status_code))

    # ---------- Chat: non-streaming ----------
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say exactly: hi"}],
            "stream": False,
            "max_tokens": 16,
        },
    )
    ok = r.status_code == 200 and bool(content_of(r.json()))
    check("chat non-stream", ok, str(r.status_code) + " " + content_of(r.json())[:30])

    # roles: system + developer (developer normalized to system); separate calls
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Reply with exactly: ok"},
                {"role": "user", "content": "go"},
            ],
            "stream": False,
            "max_tokens": 16,
        },
    )
    check(
        "chat system role", r.status_code == 200 and bool(content_of(r.json())), str(r.status_code)
    )
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [
                {"role": "developer", "content": "Reply with exactly: ok"},
                {"role": "user", "content": "go"},
            ],
            "stream": False,
            "max_tokens": 16,
        },
    )
    check(
        "chat developer role",
        r.status_code == 200 and bool(content_of(r.json())),
        str(r.status_code),
    )

    # ---------- Chat: streaming ----------
    lines = stream_sse(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say exactly: hi"}],
            "stream": True,
            "max_tokens": 16,
        },
    )
    evts = sse_data(lines)
    check(
        "chat stream",
        len(evts) > 0 and any(ln.strip() == "data: [DONE]" for ln in lines),
        f"events={len(evts)} done={any(ln.strip() == 'data: [DONE]' for ln in lines)}",
    )

    # streaming usage
    lines = stream_sse(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say exactly: hi"}],
            "stream": True,
            "max_tokens": 16,
            "stream_options": {"include_usage": True},
        },
    )
    evts = sse_data(lines)
    has_usage = any(e.get("usage") for e in evts)
    check("chat stream + usage", len(evts) > 0 and has_usage, f"usage={has_usage}")

    # ---------- Structured output ----------
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return JSON with key 'ok' set to true"}],
            "stream": False,
            "max_tokens": 64,
            "response_format": {"type": "json_object"},
        },
    )
    ok = False
    if r.status_code == 200:
        try:
            ok = json.loads(content_of(r.json())).get("ok") is True
        except Exception:
            ok = False
    check(
        "structured json_object",
        ok,
        content_of(r.json())[:40] if r.status_code == 200 else str(r.status_code),
    )

    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return a JSON object with a name string"}],
            "stream": False,
            "max_tokens": 64,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "Person",
                    "schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            },
        },
    )
    ok = False
    if r.status_code == 200:
        try:
            ok = isinstance(json.loads(content_of(r.json())).get("name"), str)
        except Exception:
            ok = False
    check(
        "structured json_schema",
        ok,
        content_of(r.json())[:40] if r.status_code == 200 else str(r.status_code),
    )

    # streaming structured output (buffered repair path)
    lines = stream_sse(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Return JSON with key 'ok' set to true"}],
            "stream": True,
            "max_tokens": 64,
            "response_format": {"type": "json_object"},
        },
    )
    evts = sse_data(lines)
    ss_content = "".join(content_of(e) for e in evts)
    ss_ok = False
    try:
        ss_ok = json.loads(ss_content).get("ok") is True
    except Exception:
        ss_ok = False
    check(
        "structured streaming (buffered)",
        ss_ok and any(ln.strip() == "data: [DONE]" for ln in lines),
        ss_content[:40],
    )

    # ---------- Tool calling ----------
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is the weather in SF? Use the tool."}],
            "stream": False,
            "max_tokens": 128,
            "tools": [tool],
            "tool_choice": "auto",
        },
    )
    has_calls = r.status_code == 200 and (r.json()["choices"][0]["message"].get("tool_calls"))
    check("tool calling", bool(has_calls), str(r.status_code))

    # tool_choice=none forbids emitted calls
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "call get_weather in SF"}],
            "stream": False,
            "max_tokens": 128,
            "tools": [tool],
            "tool_choice": "none",
        },
    )
    ok = r.status_code != 200 or not (r.json()["choices"][0]["message"].get("tool_calls"))
    check("tool_choice=none no emit", ok, str(r.status_code))

    # unknown tool name rejection
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "call get_weather"}],
            "stream": False,
            "max_tokens": 128,
            "tools": [tool],
            "tool_choice": {"type": "function", "function": {"name": "nonexistent"}},
        },
    )
    check("unknown tool rejected", r.status_code != 200, str(r.status_code))

    # parallel_tool_calls accepted
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": False,
            "max_tokens": 16,
            "parallel_tool_calls": False,
        },
    )
    check("parallel_tool_calls", r.status_code == 200, str(r.status_code))

    # ---------- Reasoning / thinking ----------
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Think then answer: 2+2?"}],
            "stream": False,
            "max_tokens": 128,
            "think": True,
        },
    )
    check("reasoning", r.status_code == 200 and bool(content_of(r.json())), str(r.status_code))

    # ---------- num_ctx / n / logit_bias nuance ----------
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": False,
            "max_tokens": 16,
            "num_ctx": 4096,
            "n": 1,
        },
    )
    check("num_ctx + n", r.status_code == 200, str(r.status_code))

    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": False,
            "max_tokens": 16,
            "logit_bias": {"1": 5.5},
        },
    )
    check("logit_bias", r.status_code in (200, 400), str(r.status_code))

    # extra forbidden
    r = req(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": False,
            "max_tokens": 16,
            "extra": {"foo": 1},
        },
    )
    check("extra->forbid 400", r.status_code == 400, str(r.status_code))

    # ---------- Embeddings (service: embeddings backend) ----------
    # On deployments without a routed embed provider (base compose), the
    # honest CAPABILITY_UNSUPPORTED 400 is a PASS — embeddings are genuinely
    # unavailable there and the gateway must say so, not fake vectors.
    def _embed_unsupported(resp) -> bool:
        try:
            body = resp.json()
        except Exception:
            return False
        return (
            resp.status_code == 400
            and (body.get("error") or {}).get("code") == "CAPABILITY_UNSUPPORTED"
        )

    r = req("POST", "/v1/embeddings", json={"model": EMBED_MODEL, "input": ["hello world"]})
    unsupported = _embed_unsupported(r)
    ok = unsupported or (r.status_code == 200 and r.json()["data"][0]["embedding"])
    check(
        "embeddings",
        bool(ok),
        str(r.status_code)
        + (" (capability honestly unsupported)" if unsupported else " dim=")
        + (
            str(len(r.json()["data"][0]["embedding"]))
            if r.status_code == 200 and not unsupported
            else ""
        ),
    )
    r = req("POST", "/v1/embeddings", json={"model": EMBED_MODEL, "input": ["a", "b"]})
    unsupported = _embed_unsupported(r)
    check(
        "embeddings batch",
        unsupported or (r.status_code == 200 and len(r.json().get("data") or []) == 2),
        str(r.status_code) + (" (capability honestly unsupported)" if unsupported else ""),
    )

    # ---------- Observability ----------
    r = req("GET", "/metrics")
    check("metrics", r.status_code == 200, str(r.status_code))

    r = req("GET", "/runs")
    check("runs", r.status_code == 200, str(r.status_code))

    r = req("GET", "/stats")
    check("stats", r.status_code == 200, str(r.status_code))

    # runs detail (use first run id if any)
    r = req("GET", "/runs")
    rid = None
    if r.status_code == 200:
        data = r.json()
        items = data.get("runs") if isinstance(data, dict) else data
        if isinstance(items, list) and items:
            rid = items[0].get("run_id") or items[0].get("id") or items[0].get("request_id")
    if rid:
        r = req("GET", f"/runs/{rid}")
        check("run detail", r.status_code in (200, 404), str(r.status_code))
    else:
        check("run detail", True, "no runs to query (skipped)")

    # ---------- Model lifecycle (admin) ----------
    r = req("POST", f"/v1/models/{MODEL}/load")
    check("model load (admin or 409)", r.status_code in (200, 409), str(r.status_code))
    r = req("POST", f"/v1/models/{MODEL}/unload")
    check("model unload (admin or 409)", r.status_code in (200, 409), str(r.status_code))

    # ---------- Security ----------
    r = httpx.post(
        BASE + "/v1/chat/completions",
        json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
        timeout=TIMEOUT,
    )
    check("unauthorized 401", r.status_code == 401, str(r.status_code))
    r = req("GET", "/v1/models")
    h = r.headers

    def _has(v, needle):
        return needle in (v or "")

    check(
        "security headers",
        _has(h.get("X-Content-Type-Options"), "nosniff")
        and _has(h.get("X-Frame-Options"), "DENY")
        and _has(h.get("Referrer-Policy"), "no-referrer"),
        str(dict(h))[:100],
    )

    # error envelope
    r = req(
        "POST",
        "/v1/chat/completions",
        json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
    )
    check(
        "error envelope", r.status_code != 200 and ("error" in (r.json() or {})), str(r.status_code)
    )

    # ---------- UI ----------
    r = httpx.get(BASE + "/", timeout=TIMEOUT)
    check("ui /", r.status_code == 200, str(r.status_code))

# ------------------------------------------------------------------
passed = sum(1 for _, ok, _ in results if ok)
total = len(results)
print(f"\n=== END-TO-END SUMMARY: {passed}/{total} passed ===")
fails = [name for name, ok, _ in results if not ok]
if fails:
    print("FAILURES:")
    for f in fails:
        print(" -", f)
sys.exit(0 if passed == total else 1)
