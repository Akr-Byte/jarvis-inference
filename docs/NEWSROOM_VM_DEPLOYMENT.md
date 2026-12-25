# Newsroom VM Deployment (jarvis-inference)

CPU-only deployment guidance for the Newsroom inference VM running **Gemma 3 4B** (chat), **Nomic Embed Text** (embeddings), and optional **SDXL Turbo** (image generation) behind `jarvis-inference`.

This guide distinguishes the repository's larger reference Compose profile from the actual small VM. Do not assume all services can run concurrently on an 8 GB VM.

## Actual VM profile and limits

The tested target discussed for the small Proxmox host is:

- Ubuntu Server 24.04 LTS
- **2 vCPU, 8 GiB RAM**
- **32 GiB virtual disk**, with the Ubuntu root LVM filesystem expanded to approximately **30 GiB**
- CPU-only; no GPU or CUDA device
- Recommended **4 GiB swap** as an OOM safety net, not as a performance upgrade. Check with `swapon --show` before creating swap; do not create a second swap file if one already exists.
- Docker Engine, Docker Compose v2, Git, and Hugging Face CLI installed on the VM.

The host discussed for this profile is an Intel Core i5-6500 with 16 GiB total RAM and no discrete GPU. Leave memory and CPU headroom for Proxmox and other VMs.

### What is realistic on 2 vCPU / 8 GiB

| Workload | Guidance |
|---|---|
| Gemma 3 4B Q4_K_M chat | Primary workload; start with one active generation and conservative context/concurrency. |
| Nomic Embed Text Q8_0 | Small dedicated embedding service; keep batches modest. |
| SDXL Turbo | Experimental, CPU-only, **on-demand only**. Do not run concurrently with Gemma or embeddings on this VM. |
| SDXL Base | Not the recommended model for this constrained profile. Prefer testing SDXL Turbo first. |

SDXL Turbo is designed for very few denoising steps (typically 1–4), but that does not make CPU inference lightweight. On a 2-vCPU CPU-only VM, generation may take many minutes and can be slower depending on quantization, build, resolution, and memory pressure. Begin at **512×512**, one image at a time. Treat this as workflow validation, not a production image-generation service.

Swap can reduce the chance of an out-of-memory kill, but it does not make inference faster. Sustained swapping will make generation extremely slow and can affect the Proxmox host.

## Compose profile and resource limits

The newsroom Compose file is tuned as a conservative starting point for the
actual **2 vCPU / 8 GiB** VM:

| Service | CPU quota | Memory limit | Runtime policy |
|---|---:|---:|---|
| Gemma 3 4B | 1.25 CPU | 5.5 GiB | One generation slot, 8K context |
| Nomic embeddings | 0.25 CPU | 768 MiB | Separate small embedding service |
| Gateway | 0.5 CPU | 512 MiB | Queue requests; do not run model inference here |

The CPU quotas total 2 vCPU. The memory limits leave some room for Ubuntu,
Docker and filesystem cache, but they are ceilings rather than reservations;
actual usage must be checked on the VM after loading the real GGUF files.
Start with one chat generation at a time. The gateway queue is intentionally
small, and embedding batches are capped to avoid large transient allocations.

The SD service has a separate 2 CPU / 6 GiB limit and is **exclusive/on-demand**.
Never run SDXL Turbo concurrently with Gemma or Nomic on this 8 GiB VM.

### Text + embedding mode (default for the 8 GiB VM)

Pull the prebuilt engine images and build only the Akr-Byte gateway:

```bash
docker compose -f docker-compose.newsroom-vm.yml pull
docker compose -f docker-compose.newsroom-vm.yml build jarvis-inference
docker compose -f docker-compose.newsroom-vm.yml up -d
```

Monitor memory and CPU after model load:

```bash
docker stats --no-stream
free -h
vmstat 1 5
```

Do not increase context, parallel slots, batch sizes, or cache sizes without
measuring resident memory, latency and Proxmox host pressure.

### Image-generation mode (exclusive, on-demand)

Stop the text/embedding services before starting SDXL Turbo:

```bash
docker compose -f docker-compose.newsroom-vm.yml stop \
  jarvis-inference llama-small-server llama-embed-server

docker compose -f docker-compose.newsroom-vm.yml --profile image-generation build sd-server
docker compose -f docker-compose.newsroom-vm.yml --profile image-generation up -d sd-server
```

After the image job completes, stop SD and restore text + embeddings:

```bash
docker compose -f docker-compose.newsroom-vm.yml stop sd-server

docker compose -f docker-compose.newsroom-vm.yml up -d \
  llama-small-server llama-embed-server jarvis-inference
```

This deliberately trades simultaneous availability for predictable memory use. Do not accept concurrent chat and image-generation jobs on this small VM. Enforce one image job at a time in the caller/queue as well.

## Install prerequisites on Ubuntu 24.04

Install Git and the packages needed to add Docker's official APT repository:

```bash
sudo apt update
sudo apt install -y ca-certificates curl git
```

Install Docker Engine, CLI, containerd, Buildx, and Compose v2 from Docker's official repository:

```bash
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
  -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io \
  docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
```

Allow the current user to run Docker without `sudo` (membership in the `docker` group grants root-equivalent privileges):

```bash
sudo usermod -aG docker "$USER"
newgrp docker
docker --version
docker compose version
git --version
docker run --rm hello-world
```

## Hugging Face CLI on Ubuntu 24.04

Ubuntu 24.04 enforces PEP 668 for its system Python. **Do not** use `sudo pip install` or `--break-system-packages`. Install the Hugging Face CLI in an isolated pipx environment:

```bash
sudo apt update
sudo apt install -y pipx python3-full
pipx ensurepath
```

If the current shell does not yet see pipx applications, reload Bash and explicitly add the pipx bin directory:

```bash
source ~/.bashrc
export PATH="$HOME/.local/bin:$PATH"
```

Install and verify the current CLI:

```bash
pipx install huggingface_hub
hf --version
```

If `hf` is still not found, run it by its full path: `~/.local/bin/hf --version`. Add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` if needed.

Authenticate only when the repository requires it:

```bash
hf auth login
```

For Python application dependencies, use a project virtual environment (`python3 -m venv .venv`) rather than installing packages into system Python.

## GitHub read-only access

For private repository cloning/pulling, create a fine-grained GitHub PAT scoped to only the required Akr-Byte repositories, with **Contents: Read-only** and the automatically required Metadata read permission. Do not grant write permissions.

Clone over HTTPS and enter the PAT at the password prompt:

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
```

If using Git's `credential.helper store`, note that it stores the token in plaintext (protect the file with `chmod 600 ~/.git-credentials` and restrict VM access). Never put the token in the remote URL, scripts, shell history, or a committed `.env` file. Prefer a dedicated read-only credential for this VM; use a separate credential for development pushes/PRs.

## Download models (llama.cpp / GGUF)

Create model directories:

```bash
mkdir -p ~/models/gemma3-4b ~/models/nomic-embed-text ~/models/stable-diffusion
```

Gemma 3 4B IT Q4_K_M (chat/planning/rewrites):

```bash
hf download bartowski/google_gemma-3-4b-it-GGUF \
  google_gemma-3-4b-it-Q4_K_M.gguf \
  --local-dir ~/models/gemma3-4b
mv -n ~/models/gemma3-4b/google_gemma-3-4b-it-Q4_K_M.gguf \
  ~/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf
```

Nomic Embed Text v1.5 Q8_0 (embeddings):

```bash
hf download nomic-ai/nomic-embed-text-v1.5-GGUF \
  nomic-embed-text-v1.5.Q8_0.gguf \
  --local-dir ~/models/nomic-embed-text
```

### SDXL Turbo model format warning

The SD service in `docker-compose.newsroom-vm.yml` packages a pinned official stable-diffusion.cpp CPU release binary (no local C++ compilation) and expects a compatible **SDXL Turbo GGUF** at:

```text
~/models/stable-diffusion/sdxl_turbo-q4_0.gguf
```

The original Hugging Face SDXL Base or SDXL Turbo `.safetensors` repository is **not** that GGUF file and cannot simply be downloaded into this path and used by this Compose service. A compatible conversion/quantization and its VAE/config assets may be required. Do not use a guessed community repository or assume the file is exactly 2.6 GB; verify the model source, format, license, and checksums before downloading. The deployment guide intentionally does not provide an unverified GGUF download URL.

SDXL Base and SDXL Turbo are different checkpoints. For this low-resource image-generation experiment, use SDXL Turbo rather than downloading SDXL Base as a substitute.

Verify the expected files:

```bash
ls -lh ~/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf \
       ~/models/nomic-embed-text/nomic-embed-text-v1.5.Q8_0.gguf \
       ~/models/stable-diffusion/sdxl_turbo-q4_0.gguf
```

If filenames or locations differ, update the model path defaults in `docker-compose.newsroom-vm.yml` (preferred, config-in-code) or the corresponding deployment variable. Paths must resolve under `/models/...` inside containers.

## Deploy and configure the gateway

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference

# Secrets only; never commit .env.
cp .env.newsroom-vm.example .env
chmod 600 .env
# Edit .env and set INFERENCE_API_KEY and SD_SERVER_API_KEY.

# Provider routing: chat -> Gemma; embeddings -> Nomic.
cp .env.example .env
cp config/providers.nomic-embeddings.example.yaml config/providers.yaml
chmod 644 config/providers.yaml
```

Set the model directory to an absolute host path for Compose (tilde expansion is not guaranteed in bind-mount paths), then start in text + embedding mode using the service-specific command in the Compose section above. Do not start the SD service until the text/embedding services have been stopped.

```bash
export MODEL_DIRECTORY="$HOME/models"
```

## Remote access (Newsroom VM -> inference VM)

- The gateway publishes `${INFERENCE_BIND_HOST:-0.0.0.0}:${INFERENCE_PORT:-8080}:8080`. Keep the port restricted to trusted private-network clients with the host firewall.
- From the Newsroom VM, set `INFERENCE_BASE_URL=http://<INFERENCE_VM_IP>:8080/v1` and use the same `INFERENCE_API_KEY`.
- SD is exposed on `${SD_BIND_HOST:-0.0.0.0}:${SD_SERVER_PORT:-8095}`; the Newsroom client uses `SD_SERVER_URL` and `SD_SERVER_API_KEY` directly.
- Do not expose inference ports publicly without an authenticated, deliberately configured network boundary.

## Operations and monitoring

```bash
# Status and resource use
docker compose -f docker-compose.newsroom-vm.yml ps
docker stats --no-stream
free -h
swapon --show
df -h /

# Gateway and model logs
docker compose -f docker-compose.newsroom-vm.yml logs -f \
  jarvis-inference llama-small-server llama-embed-server

# Image service logs (only while in image mode)
docker compose -f docker-compose.newsroom-vm.yml logs -f sd-server

# Health checks (text mode)
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready

# Restart after config changes (do not rebuild upstream engines)
docker compose -f docker-compose.newsroom-vm.yml pull llama-small-server llama-embed-server
docker compose -f docker-compose.newsroom-vm.yml build jarvis-inference
docker compose -f docker-compose.newsroom-vm.yml up -d \\
  llama-small-server llama-embed-server jarvis-inference

# Stop the deployment
docker compose -f docker-compose.newsroom-vm.yml down
```

For the 8 GiB CPU-only profile, monitor `docker stats`, `free -h`, swap activity, host memory, and `/v1/runtime/status` before changing concurrency or context. Keep one active generation, queue other work, and unload/switch workloads rather than running Gemma and SDXL together.

## Repository-specific notes

- `scripts/install.sh` is **not** used for this VM profile; it targets the default `docker-compose.yml` stack.
- Do not commit `.env`, `config/providers.yaml`, Hugging Face tokens, or GitHub PATs.
- The Compose file's current 3-vCPU/10-GiB-oriented limits are not yet a validated resource profile for the actual 2-vCPU/8-GiB VM. Treat the 8-GiB deployment as a constrained staging/validation setup until a dedicated Compose tuning change is implemented and tested.
