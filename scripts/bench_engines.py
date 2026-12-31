#!/usr/bin/env python3
"""Benchmark local inference engines on this host and compare them.

Engines covered:
  * mainline llama.cpp  -- `llama-bench` from the pinned jarvis-llama image
    (docker, --entrypoint /opt/llama.cpp/llama-bench) or a local binary.
  * ik_llama.cpp        -- forked llama.cpp kernels, local `llama-bench`.
  * vLLM / SGLang       -- probed, not run: their CPU paths require AVX-512
    (absent on hybrid Intel consumer CPUs where E-cores/P-cores fuse it
    off) and serve HF weights rather than GGUF, so on a CPU-only host the
    honest result is "not viable here" with the probe evidence attached.

Usage:
  python scripts/bench_engines.py --models-dir ~/models \
      --ik-bench /path/to/ik_llama.cpp/build/bin/llama-bench \
      --out-md benchmarks/engine-comparison.md

  # Re-render a report from a previous raw run without re-benching:
  python scripts/bench_engines.py --from-results /tmp/bench.txt --out-md report.md
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROW_RE = re.compile(
    r"\|\s*(?P<model>[^|]+?)\s*\|\s*(?P<size>[\d.]+\s*\w+)\s*\|\s*(?P<params>[^|]+?)\s*\|"
    r"\s*(?P<backend>\w+)\s*\|\s*(?P<threads>\d+)\s*\|\s*(?P<test>pp\d+|tg\d+)\s*\|"
    r"\s*(?P<tps>[\d.]+)\s*(?:±\s*([\d.]+))?\s*\|"
)


def host_facts() -> dict[str, object]:
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[-1].split())
                break
    return {
        "avx2": "avx2" in flags,
        "avx512f": "avx512f" in flags,
        "avx_vnni": "avx_vnni" in flags,
        "vllm_installed": shutil.which("vllm") is not None,
        "sglang_installed": shutil.which("sglang") is not None,
    }


def parse_results(text: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    engine = "unknown"
    threads = None
    for line in text.splitlines():
        if line.startswith("=== "):
            m = re.match(r"=== (\S+) (\S+) threads=(\d+)", line)
            if m:
                engine, _model, threads = m.group(1), m.group(2), int(m.group(3))
            continue
        m = ROW_RE.search(line)
        if m:
            rows.append(
                {
                    "engine": engine,
                    "model": m.group("model").strip(),
                    "size": m.group("size").strip(),
                    "params": m.group("params").strip(),
                    "backend": m.group("backend").strip(),
                    "threads": int(m.group("threads")) if threads is None else threads,
                    "test": m.group("test"),
                    "tps": float(m.group("tps")),
                }
            )
    return rows


def run_bench(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    return proc.stdout


def bench_engine(
    engine: str,
    bench_cmd_prefix: list[str],
    models: list[str],
    threads_list: list[int],
    pp: int,
    tg: int,
    reps: int,
) -> str:
    out: list[str] = []
    for model in models:
        for threads in threads_list:
            out.append(f"=== {engine} {model} threads={threads}")
            out.append(
                run_bench(
                    [
                        *bench_cmd_prefix,
                        "-m",
                        model,
                        "-t",
                        str(threads),
                        "-p",
                        str(pp),
                        "-n",
                        str(tg),
                        "-r",
                        str(reps),
                        "-o",
                        "md",
                    ]
                )
            )
    return "\n".join(out)


def render_report(rows: list[dict[str, object]], facts: dict[str, object]) -> str:
    lines = [
        "# Engine comparison (local host)",
        "",
        f"Host probes: AVX2={facts['avx2']} AVX-512F={facts['avx512f']} "
        f"AVX-VNNI={facts['avx_vnni']} vllm={facts['vllm_installed']} "
        f"sglang={facts['sglang_installed']}.",
        "",
        "| Engine | Model | Threads | Prefill pp512 (t/s) | Decode tg128 (t/s) |",
        "|---|---|---:|---:|---:|",
    ]
    by_key: dict[tuple[str, str, int], dict[str, float]] = {}
    for row in rows:
        key = (str(row["engine"]), str(row["model"]), int(row["threads"]))  # type: ignore[arg-type]
        by_key.setdefault(key, {})[str(row["test"])] = float(row["tps"])  # type: ignore[arg-type]
    for (engine, model, threads), tests in sorted(by_key.items()):
        pp = tests.get("pp512")
        tg = tests.get("tg128")
        pp_s = f"{pp:.2f}" if pp is not None else ""
        tg_s = f"{tg:.2f}" if tg is not None else ""
        lines.append(f"| {engine} | {model} | {threads} | {pp_s} | {tg_s} |")
    lines += [
        "",
        "## vLLM / SGLang on this host",
        "",
        "Not benched: both engines target GPU continuous batching. Their CPU",
        "paths want AVX-512 (absent above on hybrid Intel) and serve HF/Safetensors",
        "weights (FP16/BF16 ~4x the bytes/token of Q4 GGUF), so llama.cpp-family",
        "engines win on CPU-only hosts before tuning starts. Revisit only with a",
        "discrete GPU. SYCL/Vulkan on Intel iGPU measured ~5 tok/s vs ~17 tok/s",
        "CPU in community reports and shares the same RAM bandwidth -- skipped.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default=str(Path.home() / "models"))
    parser.add_argument(
        "--models", nargs="*", default=None, help="GGUF paths relative to --models-dir"
    )
    parser.add_argument("--threads", nargs="*", type=int, default=[8, 12, 16])
    parser.add_argument("--pp", type=int, default=512)
    parser.add_argument("--tg", type=int, default=128)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--mainline-image", default="ghcr.io/akr-byte/jarvis-llama:main")
    parser.add_argument("--mainline-bench", default=None, help="local mainline llama-bench path")
    parser.add_argument("--ik-bench", default=None, help="local ik_llama llama-bench path")
    parser.add_argument("--from-results", default=None, help="parse an existing raw results file")
    parser.add_argument("--out-md", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    facts = host_facts()
    if args.from_results:
        rows = parse_results(Path(args.from_results).read_text())
    else:
        models = args.models or [
            "gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf",
            "Qwen_Qwen3-8B/Qwen_Qwen3-8B-Q4_K_M.gguf",
            "qwen3-coder-30b-a3b-instruct/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
        ]
        models_dir = Path(args.models_dir).expanduser()
        chunks: list[str] = []
        if args.mainline_bench:
            prefix = [args.mainline_bench]
            chunks.append(
                bench_engine(
                    "MAINLINE",
                    prefix,
                    [str(models_dir / m) for m in models],
                    args.threads,
                    args.pp,
                    args.tg,
                    args.reps,
                )
            )
        else:
            # The image entrypoint is entrypoint.sh (starts llama-server);
            # llama-bench must be invoked by absolute path as the entrypoint.
            prefix = [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "/opt/llama.cpp/llama-bench",
                "--cpus=28",
                "-v",
                f"{models_dir}:/models:ro",
                args.mainline_image,
            ]
            chunks.append(
                bench_engine(
                    "MAINLINE",
                    prefix,
                    [f"/models/{m}" for m in models],
                    args.threads,
                    args.pp,
                    args.tg,
                    args.reps,
                )
            )
        if args.ik_bench:
            chunks.append(
                bench_engine(
                    "IK",
                    [args.ik_bench],
                    [str(models_dir / m) for m in models],
                    args.threads,
                    args.pp,
                    args.tg,
                    args.reps,
                )
            )
        rows = parse_results("\n".join(chunks))

    report = render_report(rows, facts)
    if args.out_md:
        Path(args.out_md).write_text(report)
    else:
        print(report)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"host": facts, "rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
