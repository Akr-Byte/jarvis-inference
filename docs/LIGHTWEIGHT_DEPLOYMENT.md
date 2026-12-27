# Lightweight Inference Deployment

A compact, CPU-only deployment profile for running small local models behind
the Jarvis Inference API. It is intended for low-volume automation, scheduled
jobs, text processing, lightweight planning, embeddings and optional image
generation—not for hosting large concurrent chat workloads.

The profile is generic: it can serve Jarvis CLI, AI Stack, Forge, a scheduler,
or any other authenticated OpenAI-compatible client. It is not tied to a
particular application or newsroom.

## Reference host

- Ubuntu Server 24.04 LTS
- 2 vCPU and 8 GiB RAM
- 30–32 GiB disk (keep model files on a separate volume if possible)
- CPU-only; no CUDA device
- Optional 4 GiB swap as an OOM safety net, not a performance upgrade

The limits below are conservative starting points. Measure actual resident
memory, swap activity and latency on the target host before increasing context,
parallelism or batch sizes.

## Included workloads

| Workload | Default policy |
|---|---|
| Small chat/planning model | Gemma 3 4B Q4_K_M; one generation slot; 32K context (Newsroom-ready; validate RAM on 8 GiB hosts) |
| Embeddings | Nomic Embed Text v1.5; separate small service |
| Scheduled automation | Requests go through the gateway's bounded queue; avoid overlapping heavy generations |
| Image generation | SDXL Turbo runtime included; start on-demand and exclusively on this host |
| OCR | Tesseract sidecar always available at `http://127.0.0.1:8096`; no model download required |

SDXL Turbo on 2 CPU cores is experimental and may take many minutes per image.
Start at 512×512, one image at a time. Do not run SDXL concurrently with the
chat and embedding services on this 8 GiB profile. The caller/scheduler should
serialize image jobs and defer them while the service is busy.

## Resource profile

| Service | CPU quota | Memory limit | Policy |
|---|---:|---:|---|
| Small chat model | 1.25 CPU | 5.5 GiB | One active generation; 32K context |
| Nomic embeddings | 0.20 CPU | 768 MiB | Separate small service |
| Jarvis gateway | 0.4 CPU | 512 MiB | Bounded queue and admission control |
| SDXL Turbo | 2 CPU | 6 GiB | Separate on-demand mode; stop text services first |

The normal text/embedding/gateway/OCR CPU quotas total about 2 vCPU. Container memory limits are
ceilings, not reservations. The SD service has separate limits and must not
run concurrently with the text stack on this reference host.

## Install prerequisites

Install Docker Engine and Compose v2 from Docker's official Ubuntu repository.
Also install Git and pipx if you need the Hugging Face CLI:

```bash
sudo apt update
sudo apt install -y ca-certificates curl git pipx python3-full
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
newgrp docker
pipx ensurepath
pipx install huggingface_hub
hf --version
```

Ubuntu uses PEP 668: do not install Python packages into system Python with
`sudo pip` or `--break-system-packages`.

## Prepare configuration and models

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
cp .env.lightweight.example .env
chmod 600 .env
# Edit .env: set strong, unique INFERENCE_API_KEY and SD_SERVER_API_KEY values.
cp config/providers.example.yaml config/providers.yaml
chmod 644 config/providers.yaml
mkdir -p "$HOME/models/gemma3-4b" "$HOME/models/nomic-embed-text" "$HOME/models/stable-diffusion"
export MODEL_DIRECTORY="$HOME/models"
```

Compose bind mounts require an absolute path; a literal `~/models` is not
expanded. Keep `MODEL_DIRECTORY` exported in the shell used for Compose.

Download the small chat and embedding models before running `./deploy-lightweight.sh`:

```bash
hf download bartowski/google_gemma-3-4b-it-GGUF google_gemma-3-4b-it-Q4_K_M.gguf --local-dir "$MODEL_DIRECTORY/gemma3-4b"
mv -n "$MODEL_DIRECTORY/gemma3-4b/google_gemma-3-4b-it-Q4_K_M.gguf" "$MODEL_DIRECTORY/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf"
hf download nomic-ai/nomic-embed-text-v1.5-GGUF nomic-embed-text-v1.5.Q8_0.gguf --local-dir "$MODEL_DIRECTORY/nomic-embed-text"
```

### SDXL Turbo model format

The SD runtime uses stable-diffusion.cpp and expects a compatible SDXL Turbo
GGUF at `$MODEL_DIRECTORY/stable-diffusion/sdxl_turbo-q4_0.gguf`. A Hugging
Face SDXL `.safetensors` checkpoint is not interchangeable with this GGUF.
Verify the conversion/quantization source, license, required VAE/configuration
files and checksums before downloading.

## Start text and embeddings

Pull the prebuilt engine images and build only the Jarvis gateway:

```bash
./deploy-lightweight.sh
```

By default the script pulls published llama/SD runtime images from GHCR. Use `--build-engines` to skip pull and build llama/SD locally from `modules/llama` / `modules/stable-diffusion` on the same VM (for image mode: `./deploy-lightweight.sh --image-generation --build-engines`).

## Run image generation (exclusive mode)

On an 8 GiB host, stop text and embedding services before image generation:

```bash
./deploy-lightweight.sh --image-generation
```

After the image job finishes:

```bash
./deploy-lightweight.sh --text
```

## Run SD alongside text stack (10 GiB+ RAM)

If the VM has enough RAM/swap (recommended: 10–12 GiB RAM + 8–16 GiB swap), you can keep
text/embedding/OCR/gateway running and start SD too:

```bash
./deploy-lightweight.sh --with-sd
# or build engine images locally when GHCR is unavailable:
./deploy-lightweight.sh --with-sd --build-engines
```

Manual equivalent:

```bash
# build SD image locally only if missing/unavailable from GHCR
docker build -t ${JARVIS_SD_IMAGE:-ghcr.io/akr-byte/jarvis-sd:main} modules/stable-diffusion

docker compose -f docker-compose.lightweight.yml --profile image-generation up -d sd-server
docker stats --no-stream
free -h
```

Use `./deploy-lightweight.sh --text` to return to exclusive text mode (stops SD). Monitor memory pressure;
if the host swaps heavily, return to exclusive mode or reduce `LLAMA_CTX_SIZE`/`MAX_CONTEXT_LENGTH`.

If `sd` shows unhealthy in the gateway UI but `jarvis-sd-server` is healthy, ensure `config/providers.yaml`
has `api_key_env: SD_SERVER_API_KEY` under the `sd` provider (and `SD_SERVER_API_KEY` is set in `.env`), then
restart `jarvis-inference`.

## Scheduled task integration

OCR is exposed as a small local sidecar (`POST /ocr`, multipart field `file`) at `http://127.0.0.1:8096`. Set `OCR_API_KEY` in `.env` and send it as `Authorization: Bearer ...`; omit the key only on a host-local, trusted deployment. `GET /health` is unauthenticated for container health checks. The service enforces an upload-size limit and uses Tesseract language packs installed in the image (English, Bengali and Thai; English by default). Pass `lang=eng+ben` for mixed-language pages. It is independent of the LLM lifecycle.

The scheduler calls the gateway instead of launching model processes directly:

- Text/planning jobs use `/v1/chat/completions`.
- Embedding jobs use `/v1/embeddings`.
- Keep the gateway queue bounded and allow one active generation slot for the small chat engine.
- Serialize image-generation jobs and switch to the exclusive image profile.
- Set task deadlines and idempotency keys in the scheduler; retry transient
  failures with backoff.
- Avoid overlapping long prompts, embedding batches and image jobs.

The inference server provides bounded inference APIs; it is not itself a cron
scheduler. An external scheduler or agent is responsible for task timing,
retries and idempotency.

## Load testing

See [Load Testing and Resource Sizing](LOAD_TESTING.md) for benchmark commands,
observed baselines, and the newsroom-payload sizing note (large prompts on the
2 vCPU/8 GiB reference host can exceed practical latency budgets).

## Monitoring and security

```bash
docker compose -f docker-compose.lightweight.yml ps
docker stats --no-stream
free -h
swapon --show
df -h /
docker compose -f docker-compose.lightweight.yml logs -f jarvis-inference llama-small-server llama-embed-server
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready
```

Keep `.env`, `config/providers.yaml`, Hugging Face tokens and GitHub tokens
out of Git. Keep model directories mounted read-only. Restrict gateway and SD
ports to trusted clients. Pin immutable `JARVIS_LLAMA_IMAGE` and
`JARVIS_SD_IMAGE` SHA tags for reproducible deployments. Set GHCR packages
public for unauthenticated pulls or configure read-only GHCR credentials.
