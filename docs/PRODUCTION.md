# Production deployment

Use exactly two supported deployment profiles. Do not use legacy Compose overlays.

## Lightweight VM

Reference target: Ubuntu Server 24.04, 2 vCPU, 8 GiB RAM, CPU-only and persistent model storage.

```bash
cp .env.lightweight.example .env
chmod 600 .env
export MODEL_DIRECTORY="$HOME/models"
./deploy-lightweight.sh
```

By default the script pulls published llama/SD runtime images from GHCR. Use `--build-engines` to skip pull and build llama/SD locally from `modules/llama` / `modules/stable-diffusion` on the same VM.

The lightweight profile includes Gemma 3 4B, Nomic embeddings, the gateway, SDXL Turbo and Tesseract
OCR. OCR stays available during normal inference. On 8 GiB hosts SDXL is demand-loaded and exclusive:
`./deploy-lightweight.sh --image-generation` pauses text, embedding and OCR; `./deploy-lightweight.sh --text` restores them.
On 10 GiB+ RAM hosts (with swap), SD can run alongside text/embedding/OCR via
`./deploy-lightweight.sh --with-sd` (add `--build-engines` if GHCR is unavailable).

## Full deployment

Use a larger host for coding models and additional engines:

```bash
cp .env.example .env
chmod 600 .env
export MODEL_DIRECTORY="$HOME/models"
./deploy-full.sh
```

The full deployment includes the dedicated `llama-finance-server` (Qwen3.5-4B) for FINANCE.
Optional capabilities can be enabled explicitly:

```bash
./deploy-full.sh --with-image-generation --with-moe --with-audio --with-video --with-ollama
```

## Resource and security policy

- Model weights remain on persistent host storage and are mounted read-only.
- The semantic `FINANCE` profile maps only to Qwen3.5-4B on the dedicated full-deployment
  `llama-finance-server` with no cross-model fallback; lightweight has no finance engine and fails
  closed for FINANCE rather than using Gemma (see [FINANCE_PROFILE.md](FINANCE_PROFILE.md)).
- Each service has CPU, memory and PID ceilings; limits are ceilings, not reservations.
- Gateway queues, concurrency, request timeouts, circuit breakers and graceful shutdown are bounded.
- OCR is a single-worker sidecar with upload and image-dimension limits.
- SDXL is demand-loaded; the lightweight profile runs it exclusively to avoid OOM and CPU contention.
- Keep `.env` at mode 0600 and configure strong inference and SDXL API keys.
- The deployment scripts create `config/providers.yaml` from the example with mode 0644 when absent; they run `chmod 644 config/providers.yaml`. This file contains routing metadata, not credentials. The gateway runs as UID 10001 and needs this file to be world-readable.
- Restrict gateway access to trusted private-network clients; keep engine ports private.

## Operations

```bash
docker compose -f docker-compose.lightweight.yml ps
docker stats --no-stream
free -h
swapon --show
curl -fsS http://127.0.0.1:8080/ready
curl -fsS http://127.0.0.1:8096/health
```

Use `docker-compose.yml` instead for the full deployment.
## Optional accelerated embeddings (experimental)

Both Compose profiles include the opt-in `accelerated-embeddings` service.
It is an alternative embedding engine, not a replacement for the default Nomic
llama.cpp service. It supports ONNX Runtime CPU (`EMBEDDING_ENGINE=onnx`) or
OpenVINO CPU (`EMBEDDING_ENGINE=openvino`), built separately to avoid loading
both runtimes. This is **embedding-only**, not a chat or image backend.

Prepare a compatible ONNX text encoder and tokenizer under
`$MODEL_DIRECTORY/embedding-onnx/` as `model.onnx` and `tokenizer.json`.
The encoder must accept int64 input_ids and optionally attention_mask and
token_type_ids, and export either sentence_embedding or last_hidden_state.
The service uses masked mean pooling for the latter and L2 normalization.
Model-specific prompts and pooling must be validated against the original
model before replacing existing embeddings; do not mix vectors from different
models in one index. No weights are downloaded at startup.

```bash
# Full host; defaults to ONNX Runtime
./deploy-full.sh --with-accelerated-embeddings

# Lightweight: explicitly opt in only with sufficient spare RAM
EMBEDDING_ENGINE=onnx docker compose -f docker-compose.lightweight.yml \
  --profile accelerated-embeddings up -d --build embedding-accelerated
```

Set `EMBEDDING_ENGINE=openvino` in .env and rebuild to use OpenVINO.
Configure an optional OpenAI-compatible provider at
`http://embedding-accelerated:8080/v1` with model ID
`local-embedding` (or EMBEDDING_MODEL_ID), capability `embeddings`, and
max_concurrency 1. Route only the desired embedding model to it. Set the
gateway embedding batch limit no higher than EMBEDDING_BATCH_SIZE (default 8).
The service lazy-loads on first request, serializes inference, and drops its
runtime after EMBEDDING_IDLE_SECONDS (default 300; 0 disables eviction).
CPU and memory ceilings are configurable with EMBEDDING_CPUS and
EMBEDDING_MEMORY. The lightweight VM should not run this alongside all
existing engines without measuring peak memory first.

Health checks report model presence, not a guarantee of successful inference.
Container restart policies recover exited processes; Docker does not restart a
merely unhealthy container automatically. The gateway's circuit breakers
protect requests but do not restart external containers. SDXL remains
available in both profiles and is started on demand; lightweight image mode
stops the other engines to avoid contention.

See [Resource lifecycle and recovery](RESOURCE_LIFECYCLE.md) for gateway OCR, optional idle sleep and host-side recovery.
