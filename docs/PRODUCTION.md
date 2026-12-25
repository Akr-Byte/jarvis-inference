# Production deployment

## Canonical deployment profiles

This repository maintains two supported deployment paths:

- **Lightweight:** `docker-compose.lightweight.yml` and
  `./deploy-lightweight.sh`. Small chat model, dedicated Nomic embeddings,
  and optional exclusive SDXL Turbo for a 2-vCPU / 8-GiB host.
- **Full:** `docker-compose.yml` and `./deploy-full.sh`. Small chat model,
  dedicated embeddings, optional MoE, SDXL Turbo, audio, video and Ollama engines.

Feature-specific overlays remain only for exceptional networking or GPU
configurations. Do not use them as separate deployment recipes.

## Full deployment

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
./deploy-full.sh
```

Optional services can be enabled explicitly:

```bash
./deploy-full.sh --with-image-generation
./deploy-full.sh --with-moe
./deploy-full.sh --with-audio
./deploy-full.sh --with-video
./deploy-full.sh --with-ollama
```

Flags can be combined. The full profile is intended for a larger host; enabling every model simultaneously requires enough CPU, RAM and disk bandwidth.

## Lightweight deployment

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
./deploy-lightweight.sh
```

On the 2-vCPU / 8-GiB reference host, SDXL Turbo is exclusive:

```bash
./deploy-lightweight.sh --image-generation
./deploy-lightweight.sh --text
```

The lightweight script stops chat, embeddings and gateway before starting SD,
then stops SD before restoring the text stack.

## Host and configuration

- Ubuntu Server 24.04 LTS, Docker Engine and Compose v2.
- Model directory defaults to `$HOME/models`; set `MODEL_DIRECTORY` to
  override it. The path must be absolute.
- Both scripts create `.env` and `config/providers.yaml` from tracked
  examples when missing, without overwriting existing configuration.
- Set a strong `INFERENCE_API_KEY` before deployment. Set
  `SD_SERVER_API_KEY` before enabling image generation.
- Run `chmod 600 .env` and `chmod 644 config/providers.yaml`; the gateway runs as UID 10001 and requires the provider file to be world-readable.
  Secrets belong in `.env` (0600) or secret mounts.
- Model weights remain on host storage and are mounted read-only; they are
  never baked into runtime images.

## Operations

```bash
docker compose -f docker-compose.yml ps
docker compose -f docker-compose.yml logs --tail=100 jarvis-inference
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/ready
```

For lightweight operations, replace `docker-compose.yml` with
`docker-compose.lightweight.yml`.

## Security and reproducibility

- Keep gateway access restricted to trusted networks.
- Keep unauthenticated engine ports on loopback.
- Pin `JARVIS_LLAMA_IMAGE` and `JARVIS_SD_IMAGE` to immutable SHA tags.
- Never commit `.env`, provider secrets or model weights.
