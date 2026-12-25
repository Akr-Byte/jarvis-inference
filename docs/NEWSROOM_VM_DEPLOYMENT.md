# Newsroom VM Deployment (jarvis-inference)

Small VM profile for **Newsroom-only** inference: `gemma3-4b` (text) + `nomic-embed-text` (embeddings) + `sdxl-turbo` (image, secondary/bursty). No MOE/Whisper/TTS/WAN.

## Target VM

- **Recommended:** 3 vCPU / 10 GB RAM / SSD swap 8–16 GB
- **Minimum:** 2 vCPU / 8 GB RAM only for `gemma + nomic` (no SD)
- Image generation is less frequent than text; keep SD on-demand and avoid concurrent heavy chat + SD on 10 GB.

## What the compose includes

`docker-compose.newsroom-vm.yml` (config lives in compose/code, not `.env`):

| Service | Role | Limit | Key config |
|---|---|---:|---|
| `llama-small-server` | gemma3-4b text | 2 CPU / 7 GB | `PARALLEL=2` (2 text slots), `CTX=16384` (8K/slot), `THREADS=2`, `CACHE_RAM_MIB=512` |
| `llama-embed-server` | nomic-embed-text | 1 CPU / 1 GB | 8K ctx, mean pooling |
| `sd-server` | SDXL-Turbo image | 2 CPU / 6 GB | bursty/on-demand |
| `jarvis-inference` | OpenAI-compatible gateway | 0.5 CPU / 1 GB | `MAX_CONTEXT_LENGTH=8192`, `MAX_CONCURRENT_REQUESTS=4` |

## Prerequisites (on VM)

- Docker Engine + Docker Compose v2
- `huggingface-cli` (or `hf`) for model downloads: `pip install -U "huggingface_hub[cli]"`
- GGUF models mounted at `~/models` (or set `MODEL_DIRECTORY`)

## Download models (llama.cpp / GGUF)

Create model dirs and download the exact GGUF files used by `docker-compose.newsroom-vm.yml`:

```bash
mkdir -p ~/models/gemma3-4b ~/models/nomic-embed-text ~/models/stable-diffusion

# 1) Gemma 3 4B IT Q4_K_M (~2.4 GB) - chat/planning/rewrites
huggingface-cli download bartowski/google_gemma-3-4b-it-GGUF \
  google_gemma-3-4b-it-Q4_K_M.gguf \
  --local-dir ~/models/gemma3-4b --local-dir-use-symlinks False
mv -n ~/models/gemma3-4b/google_gemma-3-4b-it-Q4_K_M.gguf \
  ~/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf

# 2) Nomic Embed Text v1.5 Q8_0 (~140 MB) - embeddings
huggingface-cli download nomic-ai/nomic-embed-text-v1.5-GGUF \
  nomic-embed-text-v1.5.Q8_0.gguf \
  --local-dir ~/models/nomic-embed-text --local-dir-use-symlinks False

# 3) SDXL-Turbo Q4_0 GGUF (~2.6 GB) - image generation (stable-diffusion.cpp)
# Must be a stable-diffusion.cpp-compatible GGUF (not the original safetensors).
# Place it at:
#   ~/models/stable-diffusion/sdxl_turbo-q4_0.gguf
# Example source (community GGUF conversion; verify checksum/source before use):
# huggingface-cli download <sd.cpp-compatible-sdxl-turbo-gguf-repo> sdxl_turbo-q4_0.gguf \
#   --local-dir ~/models/stable-diffusion --local-dir-use-symlinks False
# Or copy an existing file:
# cp /path/to/sdxl_turbo-q4_0.gguf ~/models/stable-diffusion/sdxl_turbo-q4_0.gguf
```

Verify:

```bash
ls -lh ~/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf \
       ~/models/nomic-embed-text/nomic-embed-text-v1.5.Q8_0.gguf \
       ~/models/stable-diffusion/sdxl_turbo-q4_0.gguf
```

If you use different filenames/locations, update the model path defaults in `docker-compose.newsroom-vm.yml` (preferred, config-in-code) or override the corresponding variable for your deployment. Paths must resolve under `/models/...` inside containers.

## Deploy

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference

# secrets only
cp .env.newsroom-vm.example .env
chmod 600 .env
# edit .env: set INFERENCE_API_KEY and SD_SERVER_API_KEY

# provider routing (chat -> gemma, embeddings -> nomic)
cp config/providers.nomic-embeddings.example.yaml config/providers.yaml
chmod 644 config/providers.yaml

# start
docker compose -f docker-compose.newsroom-vm.yml pull llama-small-server llama-embed-server
# Optional; pull SD only when image generation is needed:
docker compose -f docker-compose.newsroom-vm.yml --profile image-generation build sd-server
docker compose -f docker-compose.newsroom-vm.yml build jarvis-inference
docker compose -f docker-compose.newsroom-vm.yml up -d

# verify
docker compose -f docker-compose.newsroom-vm.yml ps
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready
```

## Remote access (Newsroom VM -> inference VM)

- Set `INFERENCE_BIND_HOST=0.0.0.0` (or a specific LAN IP) in `.env` only if you need host-bind override; gateway already publishes `${INFERENCE_BIND_HOST:-0.0.0.0}:${INFERENCE_PORT:-8080}:8080`.
- Keep ports restricted to trusted private-network clients (firewall/security group).
- From Newsroom VM, configure `INFERENCE_BASE_URL=http://<INFERENCE_VM_IP>:8080/v1` and the same `INFERENCE_API_KEY`.
- SD is exposed on `${SD_BIND_HOST:-0.0.0.0}:${SD_SERVER_PORT:-8095}`; Newsroom uses `SD_SERVER_URL` + `SD_SERVER_API_KEY` directly.

## Operations

```bash
# status / logs
docker compose -f docker-compose.newsroom-vm.yml ps
docker compose -f docker-compose.newsroom-vm.yml logs -f jarvis-inference llama-small-server

# restart after config change
docker compose -f docker-compose.newsroom-vm.yml build jarvis-inference && docker compose -f docker-compose.newsroom-vm.yml up -d

# stop
docker compose -f docker-compose.newsroom-vm.yml down
```

## Notes

- `scripts/install.sh` is **not** used for this VM profile (it targets the default `docker-compose.yml` llamacpp stack). Use the `docker compose -f docker-compose.newsroom-vm.yml ...` commands above.
- Do not commit `.env` or `config/providers.yaml` secrets.
- If RAM is tight: lower `LLAMA_CTX_SIZE` to `8192` and keep `LLAMACPP_PARALLEL=2`, or keep `16384` with SSD swap. Do not raise parallel/context/cache without measuring (`docker stats`, `/v1/runtime/status`).
