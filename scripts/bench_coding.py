"""Coding benchmark for choosing the model behind the coding role.

Tasks live in `benchmarks/coding/tasks/*.json` (one repo-like task each):
  name, difficulty, prompt, files, editable, tests, hidden_tests, solution

The model returns JSON {"files": {...}}; the runner enforces `editable`,
writes the repo, adds the visible + hidden tests, and runs pytest. Scores:
pass rate (overall and per difficulty), latency and output tokens/s.

  # sanity: the reference solutions must pass their own tests
  python scripts/bench_coding.py --self-test

  # compare models (any endpoint speaking the OpenAI chat API)
  python scripts/bench_coding.py \
      --model coder-30b=http://127.0.0.1:8080/v1 --api-key "$INFERENCE_API_KEY" \
      --model mellum=http://127.0.0.1:8091/v1 \
      --out /tmp/coding_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = ROOT / "benchmarks" / "coding" / "tasks"
SYSTEM = (
    "You are a careful software engineer. Make the repository's tests pass. "
    'Return ONLY a JSON object: {"files": {"path": "full new file content"}}. '
    "Include every file you changed, complete (never a diff). No prose."
)


def load_tasks(selection: str = "all") -> list[dict]:
    tasks = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        task = json.loads(path.read_text())
        if selection not in ("all",) and selection not in (
            task["name"],
            task["difficulty"],
        ):
            continue
        tasks.append(task)
    return tasks


def build_prompt(task: dict) -> str:
    parts = ["Repository files:"]
    for path, content in task["files"].items():
        parts.append(f"--- {path} ---\n{content}")
    for path, content in (task.get("tests") or {}).items():
        parts.append(f"--- {path} (tests that must pass) ---\n{content}")
    parts.append(f"Files you may change: {', '.join(task['editable'])}")
    parts.append(task["prompt"])
    return "\n\n".join(parts)


def chat(
    base_url: str, model: str, prompt: str, api_key: str, timeout: float
) -> tuple[str, float, int]:
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 4096,
        }
    ).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    elapsed = time.time() - started
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "") or ""
    tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return text, elapsed, tokens


def extract_files(text: str) -> dict:
    fenced = re.sub(r"```(?:json)?|```", "", text)
    start, end = fenced.find("{"), fenced.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        data = json.loads(fenced[start : end + 1])
    except ValueError:
        return {}
    files = data.get("files") if isinstance(data, dict) else None
    return {str(k): str(v) for k, v in files.items()} if isinstance(files, dict) else {}


def run_tests(task: dict, files: dict, timeout: int = 180) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, content in files.items():
            target = (root / path).resolve()
            if root not in target.parents:
                return False, f"path escapes the repo: {path}"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        for path, content in {
            **(task.get("tests") or {}),
            **(task.get("hidden_tests") or {}),
        }.items():
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-x"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "tests timed out"
        tail = "\n".join((proc.stdout or proc.stderr or "").splitlines()[-8:])
        return proc.returncode == 0, tail


def apply_model_output(task: dict, text: str) -> tuple[dict, int]:
    """Merge the model's files, enforcing the editable allow-list."""
    proposed = extract_files(text)
    merged = dict(task["files"])
    accepted = 0
    for path, content in proposed.items():
        if path in task["editable"]:
            merged[path] = content
            accepted += 1
    return merged, accepted


def self_test() -> int:
    failures = 0
    for task in load_tasks():
        solution = task.get("solution") or {}
        merged = dict(task["files"])
        merged.update(solution)
        ok, detail = run_tests(task, merged)
        print(f"{'PASS' if ok else 'FAIL'}  {task['name']}  ({task['difficulty']})")
        if not ok:
            failures += 1
            print(detail)
    print(f"\n{len(load_tasks()) - failures}/{len(load_tasks())} reference solutions pass")
    return 1 if failures else 0


AGENT_SYSTEM = (
    "You are a coding agent in a small repository. Act with tools - never restate "
    "the task or narrate a plan. Emit exactly ONE tool call per turn, in this format:\n"
    'TOOL: read_file {"path": "pager.py"}\n'
    'TOOL: write_file {"path": "pager.py", "content": "<full file>"}\n'
    "TOOL: run_tests {}\n"
    "TOOL: list_files {}\n"
    "You will receive an OBSERVATION after each call. When the tests pass, answer "
    "FINAL: done. Change only the editable files."
)
FINAL_RE = re.compile(r"FINAL\s*:", re.I)


TOOL_NAMES = ("read_file", "write_file", "list_files", "run_tests")


def _tool_call(text: str) -> tuple[str, dict] | None:
    """Tolerant parse: models wrap calls in <tool_call>, {"TOOL": ...}, fences...

    Find the first tool name, then the first balanced JSON object after it.
    """
    cleaned = re.sub(r"</?tool_call>", "", text or "")
    for match in re.finditer(r"\b(" + "|".join(TOOL_NAMES) + r")\b", cleaned):
        rest = cleaned[match.end() :]
        start = rest.find("{")
        if start == -1:
            continue
        depth = 0
        for i, ch in enumerate(rest[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        args = json.loads(rest[start : i + 1])
                    except ValueError:
                        break
                    return match.group(1), args if isinstance(args, dict) else {}
    return None


def agentic_run(
    base_url: str,
    model: str,
    task: dict,
    api_key: str,
    timeout: float,
    max_steps: int = 8,
) -> dict:
    """Multi-step tool loop: read/write/test until the model finishes or the
    step budget is spent. Scores final test pass, steps and latency."""
    repo = dict(task["files"])
    messages = [
        {"role": "system", "content": AGENT_SYSTEM},
        {
            "role": "user",
            "content": build_prompt(task) + "\n\nStart by reading a file or running the tests.",
        },
    ]
    started = time.time()
    steps = 0
    tool_calls = 0
    final_pass = False
    while steps < max_steps:
        steps += 1
        reply, _seconds, _tokens = agent_chat(base_url, model, messages, api_key, timeout)
        messages.append({"role": "assistant", "content": reply[:4000]})
        call = _tool_call(reply)
        if call is None:
            if FINAL_RE.search(reply or ""):
                break
            messages.append(
                {
                    "role": "user",
                    "content": "OBSERVATION: no tool call found. Use TOOL: <name> {json} or FINAL: done.",
                }
            )
            continue
        tool_calls += 1
        name, args = call
        if name == "read_file":
            path = str(args.get("path", ""))
            observation = f"{path}:\n{repo[path]}" if path in repo else f"error: no file {path!r}"
        elif name == "write_file":
            path = str(args.get("path", ""))
            if path not in task["editable"]:
                observation = f"error: {path!r} is not editable ({task['editable']})"
            else:
                repo[path] = str(args.get("content", ""))
                observation = f"wrote {path} ({len(repo[path])} chars)"
        elif name == "list_files":
            observation = "files: " + ", ".join(sorted(repo))
        elif name == "run_tests":
            ok, detail = run_tests(task, repo)
            observation = "TESTS PASSED" if ok else "TESTS FAILED\n" + detail
            if ok:
                final_pass = True
        else:
            observation = f"error: unknown tool {name!r}"
        messages.append({"role": "user", "content": f"OBSERVATION: {observation[:3000]}"})
    if not final_pass:
        final_pass, _detail = run_tests(task, repo)
    return {
        "task": task["name"],
        "difficulty": task["difficulty"],
        "ok": final_pass,
        "steps": steps,
        "tool_calls": tool_calls,
        "seconds": round(time.time() - started, 1),
    }


def agent_chat(
    base_url: str, model: str, messages: list[dict], api_key: str, timeout: float
) -> tuple[str, float, int]:
    body = json.dumps(
        {"model": model, "messages": messages, "temperature": 0, "max_tokens": 1200}
    ).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions", data=body, headers=headers
    )
    started = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    elapsed = time.time() - started
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "") or ""
    tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return text, elapsed, tokens


def bench_agentic(
    name: str,
    base_url: str,
    api_key: str,
    tasks: list[dict],
    timeout: float,
    max_steps: int,
    out: Path,
    report: dict,
) -> None:
    cases = []
    for task in tasks:
        try:
            case = agentic_run(base_url, name, task, api_key, timeout, max_steps)
        except Exception as exc:  # noqa: BLE001 - record and continue
            case = {
                "task": task["name"],
                "difficulty": task["difficulty"],
                "ok": False,
                "error": type(exc).__name__,
            }
        cases.append(case)
        print(
            f"    {case['task']}: {'pass' if case['ok'] else 'fail'} "
            f"steps={case.get('steps')} ({case.get('seconds')}s)",
            flush=True,
        )
    passed = sum(1 for c in cases if c.get("ok"))
    seconds = [c["seconds"] for c in cases if "seconds" in c]
    report[name] = {
        "cases": cases,
        "passed": passed,
        "total": len(cases),
        "steps_avg": round(sum(c.get("steps", 0) for c in cases) / len(cases), 1),
        "latency_avg_s": round(sum(seconds) / len(seconds), 1) if seconds else None,
    }
    out.write_text(json.dumps(report, indent=2))
    r = report[name]
    print(
        f"  {name}: {r['passed']}/{r['total']} agentic passed, "
        f"avg steps {r['steps_avg']}, avg {r['latency_avg_s']}s",
        flush=True,
    )


def bench_model(
    name: str,
    base_url: str,
    api_key: str,
    tasks: list[dict],
    timeout: float,
    out: Path,
    report: dict,
) -> None:
    cases = []
    for task in tasks:
        try:
            text, seconds, tokens = chat(base_url, name, build_prompt(task), api_key, timeout)
            merged, accepted = apply_model_output(task, text)
            ok, detail = run_tests(task, merged)
        except Exception as exc:  # noqa: BLE001 - record and continue
            cases.append(
                {
                    "task": task["name"],
                    "difficulty": task["difficulty"],
                    "ok": False,
                    "error": type(exc).__name__,
                }
            )
            continue
        cases.append(
            {
                "task": task["name"],
                "difficulty": task["difficulty"],
                "ok": ok,
                "files_accepted": accepted,
                "seconds": round(seconds, 1),
                "completion_tokens": tokens,
                "tokens_per_s": round(tokens / seconds, 1) if seconds and tokens else None,
                "detail": "" if ok else detail,
            }
        )
        print(
            f"    {task['name']}: {'pass' if ok else 'fail'} ({cases[-1].get('seconds')}s)",
            flush=True,
        )
    passed = sum(1 for c in cases if c.get("ok"))
    times = [c["seconds"] for c in cases if "seconds" in c]
    tps = [c["tokens_per_s"] for c in cases if c.get("tokens_per_s")]
    by_difficulty: dict[str, dict] = {}
    for c in cases:
        bucket = by_difficulty.setdefault(c["difficulty"], {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += 1 if c.get("ok") else 0
    report[name] = {
        "cases": cases,
        "passed": passed,
        "total": len(cases),
        "by_difficulty": by_difficulty,
        "latency_avg_s": round(sum(times) / len(times), 1) if times else None,
        "tokens_per_s": round(sum(tps) / len(tps), 1) if tps else None,
    }
    out.write_text(json.dumps(report, indent=2))
    r = report[name]
    print(
        f"  {name}: {r['passed']}/{r['total']} passed, avg {r['latency_avg_s']}s, "
        f"{r['tokens_per_s']} tok/s",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", default=[], help="name=base_url")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--tasks", default="all", help="all | easy | medium | hard | <task name>")
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--agentic", action="store_true", help="multi-step tool loop")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--out", default="/tmp/coding_benchmark.json")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not args.model:
        parser.error("--model or --self-test is required")
    tasks = load_tasks(args.tasks)
    if not tasks:
        parser.error(f"no tasks match {args.tasks!r}")
    out = Path(args.out)
    report = json.loads(out.read_text()) if out.exists() else {}
    for spec in args.model:
        name, url = spec.split("=", 1)
        print(f"== {name} ({url})", flush=True)
        if args.agentic:
            bench_agentic(name, url, args.api_key, tasks, args.timeout, args.max_steps, out, report)
        else:
            bench_model(name, url, args.api_key, tasks, args.timeout, out, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
