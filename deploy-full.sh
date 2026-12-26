#!/usr/bin/env bash
# Deploy the full Jarvis inference stack. Optional engines are explicitly enabled.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
COMPOSE=(docker compose -f docker-compose.yml)
PROFILES=()
usage() { echo "Usage: $0 [--with-image-generation] [--with-moe] [--with-audio] [--with-video] [--with-ollama] [--with-accelerated-embeddings] [--build-engines]"; }
BUILD_ENGINES="false"
for arg in "$@"; do
  case "$arg" in
    --with-image-generation) PROFILES+=(--profile image-generation) ;;
    --with-moe) PROFILES+=(--profile moe) ;;
    --with-audio) PROFILES+=(--profile audio) ;;
    --with-video) PROFILES+=(--profile video) ;;
    --with-accelerated-embeddings) PROFILES+=(--profile accelerated-embeddings) ;;
    --with-ollama) PROFILES+=(--profile ollama) ;;
    --build-engines) BUILD_ENGINES="true" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
fail() { echo "ERROR: $*" >&2; exit 1; }
command -v docker >/dev/null || fail "Docker is required."
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is required."
command -v curl >/dev/null || fail "curl is required."
if [[ ! -f .env ]]; then
  cp .env.example .env
  chmod 600 .env
  echo "Created .env. Set INFERENCE_API_KEY, then rerun."
  exit 1
fi
api_key="$(sed -n 's/^INFERENCE_API_KEY=//p' .env | tail -n1 | tr -d '\r')"
[[ -n "$api_key" && "$api_key" != *'<'* ]] || fail "Set a real INFERENCE_API_KEY in .env."
MODEL_DIRECTORY="${MODEL_DIRECTORY:-$HOME/models}"
[[ "$MODEL_DIRECTORY" = /* ]] || fail "MODEL_DIRECTORY must be an absolute path."
export MODEL_DIRECTORY
export WAN_HF_CACHE="${WAN_HF_CACHE:-$HOME/.cache/huggingface}"
mkdir -p "$MODEL_DIRECTORY" "$WAN_HF_CACHE"
mapfile -t gguf_models < <(find "$MODEL_DIRECTORY" -maxdepth 3 -type f -name '*.gguf' | LC_ALL=C sort)
(( ${#gguf_models[@]} > 0 )) || fail "No GGUF model found under $MODEL_DIRECTORY. Download the configured chat/embedding models first."
if [[ ! -f config/providers.yaml ]]; then
  cp config/providers.example.yaml config/providers.yaml
  chmod 644 config/providers.yaml
fi
"${COMPOSE[@]}" "${PROFILES[@]}" config --quiet
if [[ "$BUILD_ENGINES" == "true" ]]; then
  echo "Building llama runtime image locally from modules/llama"
  docker build -t "${JARVIS_LLAMA_IMAGE:-ghcr.io/akr-byte/jarvis-llama:main}" modules/llama
elif ! "${COMPOSE[@]}" "${PROFILES[@]}" pull llama-small-server llama-embed-server; then
  echo "WARN: could not pull llama runtime image; building locally from modules/llama"
  docker build -t "${JARVIS_LLAMA_IMAGE:-ghcr.io/akr-byte/jarvis-llama:main}" modules/llama
fi
if [[ " ${PROFILES[*]} " == *"image-generation"* ]]; then
  sd_key="$(sed -n 's/^SD_SERVER_API_KEY=//p' .env | tail -n1 | tr -d '\r')"
  [[ -n "$sd_key" && "$sd_key" != *'<'* ]] || fail "Set a real SD_SERVER_API_KEY in .env."
  if [[ "$BUILD_ENGINES" == "true" ]]; then
    echo "Building SD runtime image locally from modules/stable-diffusion"
    docker build -t "${JARVIS_SD_IMAGE:-ghcr.io/akr-byte/jarvis-sd:main}" modules/stable-diffusion
  elif ! "${COMPOSE[@]}" --profile image-generation pull sd-server; then
    echo "WARN: could not pull SD runtime image; building locally from modules/stable-diffusion"
    docker build -t "${JARVIS_SD_IMAGE:-ghcr.io/akr-byte/jarvis-sd:main}" modules/stable-diffusion
  fi
fi
"${COMPOSE[@]}" "${PROFILES[@]}" build jarvis-inference ocr-server
if [[ " ${PROFILES[*]} " == *"video"* ]]; then "${COMPOSE[@]}" --profile video build wan-server; fi
"${COMPOSE[@]}" "${PROFILES[@]}" up -d
port="${INFERENCE_PORT:-8080}"
for _ in {1..90}; do
  if curl -fsS "http://127.0.0.1:$port/ready" >/dev/null 2>&1; then
    "${COMPOSE[@]}" "${PROFILES[@]}" ps
    echo "Full Jarvis inference is ready at http://127.0.0.1:$port"
    exit 0
  fi
  sleep 2
done
"${COMPOSE[@]}" "${PROFILES[@]}" ps
"${COMPOSE[@]}" logs --tail=100 jarvis-inference llama-small-server llama-embed-server ocr-server
fail "Gateway did not become ready within 180 seconds."
