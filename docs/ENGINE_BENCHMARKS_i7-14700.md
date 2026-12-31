# Engine benchmark — i7-14700 (CPU-only, 2026-05)

Measured on this host to choose the default engine for the i7-14700 profile.

## Machine

- CPU: Intel i7-14700 (8 P-cores + 12 E-cores, 20 cores / 28 threads)
- RAM: 61 GiB
- GPU: Intel UHD 770 only (no discrete NVIDIA); AVX2/AVX-VNNI present, AVX-512 absent
- Governor observed: `powersave` (benchmark numbers are conservative; `performance` may be higher)
- Models: local GGUFs under `~/models` (Q4_K_M)
- Mainline: `ghcr.io/akr-byte/jarvis-llama:main` (llama.cpp b13171, `llama-bench`)
- ik_llama.cpp: local build `621fadb` (`/tmp/opencode/ik_llama.cpp/build/bin/llama-bench`)

Reproduce:
```bash
python scripts/bench_engines.py --models-dir ~/models \
  --ik-bench /tmp/opencode/ik_llama.cpp/build/bin/llama-bench \
  --out-md docs/ENGINE_BENCHMARKS_i7-14700.md
```

## Results (pp512 prompt / tg128 generation, tok/s, 2 runs)

Host probes: AVX2=True AVX-512F=False AVX-VNNI=True vllm=False sglang=False.

| Engine | Model | Threads | Prefill pp512 (t/s) | Decode tg128 (t/s) |
|---|---|---:|---:|---:|
| IK | gemma3 4B Q4_K - Medium | 8 | 93.27 | 14.88 |
| IK | gemma3 4B Q4_K - Medium | 12 | 131.17 | 17.10 |
| IK | gemma3 4B Q4_K - Medium | 16 | 170.98 | 18.47 |
| IK | qwen3 8B Q4_K - Medium | 8 | 42.05 | 7.66 |
| IK | qwen3 8B Q4_K - Medium | 12 | 59.19 | 10.60 |
| IK | qwen3 8B Q4_K - Medium | 16 | 85.13 | 12.82 |
| IK | qwen3moe 30B.A3B Q4_K - Medium | 8 | 264.03 | 31.84 |
| IK | qwen3moe 30B.A3B Q4_K - Medium | 12 | 160.77 | 29.36 |
| IK | qwen3moe 30B.A3B Q4_K - Medium | 16 | 210.41 | 28.71 |
| MAINLINE | gemma3 4B Q4_K - Medium | 8 | 187.91 | 24.15 |
| MAINLINE | gemma3 4B Q4_K - Medium | 12 | 175.26 | 23.53 |
| MAINLINE | gemma3 4B Q4_K - Medium | 16 | 215.63 | 23.37 |
| MAINLINE | qwen3 8B Q4_K - Medium | 8 | 93.53 | 13.21 |
| MAINLINE | qwen3 8B Q4_K - Medium | 12 | 88.16 | 13.90 |
| MAINLINE | qwen3 8B Q4_K - Medium | 16 | 104.59 | 13.65 |
| MAINLINE | qwen3moe 30B.A3B Q4_K - Medium | 8 | 134.03 | 27.81 |
| MAINLINE | qwen3moe 30B.A3B Q4_K - Medium | 12 | 101.76 | 25.78 |
| MAINLINE | qwen3moe 30B.A3B Q4_K - Medium | 16 | 118.29 | 24.27 |

## vLLM / SGLang on this host

Not benched: both engines target GPU continuous batching. Their CPU
paths want AVX-512 (absent above on hybrid Intel) and serve HF/Safetensors
weights (FP16/BF16 ~4x the bytes/token of Q4 GGUF), so llama.cpp-family
engines win on CPU-only hosts before tuning starts. Revisit only with a
discrete GPU. SYCL/Vulkan on Intel iGPU measured ~5 tok/s vs ~17 tok/s
CPU in community reports and shares the same RAM bandwidth -- skipped.

## Recommendation (this machine)

- **Default engine: mainline llama.cpp (`llamacpp`)**. It is the supported upstream image, has the best/most stable prefill for dense models (gemma3-4b, Qwen3-8B), and competitive MoE decode.
- **`ik_llamacpp` is an additive optional engine (`llama-ik-server`, profile `ik`)**, not a replacement. ik_llama showed higher Qwen3-Coder-30B-A3B decode in this run (31.84 tg @ t8) but less stable prefill across thread counts and is a forked runtime; keep it for A/B testing.
- **Best thread count on this host:** ~8 threads for MoE decode (coder 30B A3B), ~16 for dense prefill. Avoid oversubscribing all 28 HW threads for memory-bound decode.
- **Do not run vLLM/SGLang on this host for GGUF CPU serving.** Both target GPU continuous batching; CPU paths expect AVX-512 (absent here) and HF/Safetensors weights (much larger than Q4 GGUF). No measured tok/s advantage on this CPU-only box.
- **Intel iGPU (SYCL/Vulkan) not recommended:** community measurements show ~5 tok/s vs ~17 tok/s CPU on similar iGPU, sharing system RAM bandwidth.

## Qwen4 / bigger coding models

- **Qwen4-35B-A3B** (released 2026-04, Apache-2.0, 35B total / 3B active MoE, text) is *runnable* on this 61 GiB host with llama.cpp b13171 (image already supports `qwen4exp`, added b12969+).
- Recommended profile: `llama-qwen4-server` (`profiles: ["qwen4"]`) using `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ3_XXS` (~17.2 GiB) + `Qwen4-35B-A3B-engram` (11.5 GiB) with mmap, `--sleep-idle-seconds -1` (lazy load), `--override-kv per_layer_token_embd=CPU` (keeps Engram on CPU), and `--spec-type draft-mtp --draft-max 1` (self-speculative MTP; no draft model). Text-only: `--no-mmproj-auto`.
- **Memory budget:** do not run Qwen4 together with coder-30B + gemma-4B; run one big coding model at a time. 8k context is the safe starting point.
- **Can Qwen4 run locally for bigger coding tasks?** Yes, as a profile-gated option on this machine (CPU, modest tok/s). For sustained coding throughput, `qwen3-coder-30b-a3b` remains the practical default; Qwen4 is the newer/bigger option to validate quality/latency against.
- **Faster option than llama.cpp?** On this hardware, no measured faster CPU engine. The real speed path is: keep mainline llama.cpp, use MoE A3B models (active params small), right thread count (8), keep model hot, quantize appropriately (Q4_K_M/IQ3_XXS), and add a discrete GPU for vLLM/SGLang-class throughput.

## i7-14700 profile files

- `.env.i7-14700.example` — conservative env defaults for this host.
- `docker-compose.i7-14700.example.yml` — compose overlay (resource caps / selected profiles).
- `config/providers.yaml` / `config/providers.lightweight.yaml` — route/alias wiring; lightweight profile avoids 32k default-context startup failure.
