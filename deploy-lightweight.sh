#!/usr/bin/env bash
# Deploy the small-model inference appliance (2 vCPU / 8 GiB reference profile).
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
COMPOSE=(docker compose -f docker-compose.lightweight.yml)
MODE="text"
BUILD_ENGINES="false"
for arg in "$@"; do
  case "$arg" in
    ""|--text) MODE="text" ;;
    --image-generation) MODE="image" ;;
    --with-sd) MODE="text+sd" ;;
    --build-engines) BUILD_ENGINES="true" ;;
    -h|--help) echo "Usage: $0 [--text|--image-generation|--with-sd] [--build-engines]"; exit 0 ;;
    *) echo "Usage: $0 [--text|--image-generation|--with-sd] [--build-engines]" >&2; exit 2 ;;
  esac
done
fail() { echo "ERROR: $*" >&2; exit 1; }
command -v docker >/dev/null || fail "Docker is required."
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is required."
command -v curl >/dev/null || fail "curl is required."
if [[ ! -f .env ]]; then
  cp .env.lightweight.example .env
  chmod 600 .env
  echo "Created .env. Set INFERENCE_API_KEY (and SD_SERVER_API_KEY for image mode), then rerun."
  exit 1
fi
api_key="$(sed -n 's/^INFERENCE_API_KEY=//p' .env | tail -n1 | tr -d '\r')"
[[ -n "$api_key" && "$api_key" != *'<'* ]] || fail "Set a real INFERENCE_API_KEY in .env."
if [[ -z "${MODEL_DIRECTORY:-}" && -f .env ]]; then
  MODEL_DIRECTORY="$(sed -n 's/^MODEL_DIRECTORY=//p' .env | tail -n1 | tr -d '\r')"
fi
MODEL_DIRECTORY="${MODEL_DIRECTORY:-$HOME/models}"
[[ "$MODEL_DIRECTORY" = /* ]] || fail "MODEL_DIRECTORY must be an absolute path."
export MODEL_DIRECTORY
mkdir -p "$MODEL_DIRECTORY"
if [[ ! -f config/providers.yaml ]]; then
  # Lightweight topology (8k routes, no moe/tts/whisper services) — the
  # full-profile example would crash this profile at startup.
  cp config/providers.lightweight.yaml config/providers.yaml
  chmod 644 config/providers.yaml
fi

if [[ "$MODE" == "image" ]]; then
  sd_model="${SD_MODEL_PATH:-$MODEL_DIRECTORY/stable-diffusion/sdxl_turbo-q4_0.gguf}"
  [[ -f "$sd_model" ]] || fail "SDXL GGUF not found at $sd_model."
  sd_key="$(sed -n 's/^SD_SERVER_API_KEY=//p' .env | tail -n1 | tr -d '\r')"
  [[ -n "$sd_key" && "$sd_key" != *'<'* ]] || fail "Set a real SD_SERVER_API_KEY in .env."
  "${COMPOSE[@]}" stop jarvis-inference llama-small-server llama-embed-server ocr-server || true
  "${COMPOSE[@]}" --profile image-generation config --quiet
  if [[ "$BUILD_ENGINES" == "true" ]]; then
    echo "Building SD runtime image locally from modules/stable-diffusion"
    docker build -t "${JARVIS_SD_IMAGE:-ghcr.io/akr-byte/jarvis-sd:main}" modules/stable-diffusion
  else
    "${COMPOSE[@]}" --profile image-generation pull sd-server
  fi
  "${COMPOSE[@]}" --profile image-generation up -d sd-server
  "${COMPOSE[@]}" ps
  echo "SDXL Turbo is running in exclusive image-generation mode."
  exit 0
fi

if [[ "$MODE" == "text" ]]; then
  "${COMPOSE[@]}" stop sd-server >/dev/null 2>&1 || true
fi
mapfile -t gguf_models < <(find "$MODEL_DIRECTORY" -maxdepth 3 -type f -name '*.gguf' | LC_ALL=C sort)
(( ${#gguf_models[@]} > 0 )) || fail "No GGUF model found under $MODEL_DIRECTORY. Download Gemma and Nomic models first."
"${COMPOSE[@]}" config --quiet
if [[ "$BUILD_ENGINES" == "true" ]]; then
  echo "Building llama runtime image locally from modules/llama"
  docker build -t "${JARVIS_LLAMA_IMAGE:-ghcr.io/akr-byte/jarvis-llama:main}" modules/llama
else
  "${COMPOSE[@]}" pull llama-small-server llama-embed-server
fi
"${COMPOSE[@]}" build jarvis-inference ocr-server
"${COMPOSE[@]}" up -d llama-small-server llama-embed-server ocr-server jarvis-inference
if [[ "$MODE" == "text+sd" ]]; then
  sd_model="${SD_MODEL_PATH:-$MODEL_DIRECTORY/stable-diffusion/sdxl_turbo-q4_0.gguf}"
  [[ -f "$sd_model" ]] || fail "SDXL GGUF not found at $sd_model."
  if [[ "$BUILD_ENGINES" == "true" ]]; then
    echo "Building SD runtime image locally from modules/stable-diffusion"
    docker build -t "${JARVIS_SD_IMAGE:-ghcr.io/akr-byte/jarvis-sd:main}" modules/stable-diffusion
  else
    "${COMPOSE[@]}" --profile image-generation pull sd-server || echo "WARN: could not pull SD image; use --build-engines if missing"
  fi
  "${COMPOSE[@]}" --profile image-generation up -d sd-server
fi
port="${INFERENCE_PORT:-8080}"
for _ in {1..90}; do
  if curl -fsS "http://127.0.0.1:$port/ready" >/dev/null 2>&1; then
    "${COMPOSE[@]}" ps
    echo "Lightweight inference is ready at http://127.0.0.1:$port"
    exit 0
  fi
  sleep 2
done
"${COMPOSE[@]}" ps
"${COMPOSE[@]}" logs --tail=100 jarvis-inference llama-small-server llama-embed-server ocr-server
fail "Gateway did not become ready within 180 seconds."
