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

The lightweight profile includes Gemma 3 4B, Nomic embeddings, the gateway, SDXL Turbo and Tesseract
OCR. OCR stays available during normal inference. SDXL is demand-loaded and exclusive:
`./deploy-lightweight.sh --image-generation` pauses text, embedding and OCR; `./deploy-lightweight.sh --text` restores them.

## Full deployment

Use a larger host for coding models and additional engines:

```bash
cp .env.example .env
chmod 600 .env
export MODEL_DIRECTORY="$HOME/models"
./deploy-full.sh
```

Optional capabilities can be enabled explicitly:

```bash
./deploy-full.sh --with-image-generation --with-moe --with-audio --with-video --with-ollama
```

## Resource and security policy

- Model weights remain on persistent host storage and are mounted read-only.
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