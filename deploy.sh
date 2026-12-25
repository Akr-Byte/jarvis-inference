#!/usr/bin/env bash
# Build + deploy jarvis-inference (gateway + llama-server) locally.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ ! -f .env && -f .env.example ]]; then cp .env.example .env; chmod 600 .env; fi
# ensure shared network for forge consumers exists (optional)
docker network inspect jarvis-ai >/dev/null 2>&1 || docker network create jarvis-ai || true
docker compose build
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml up -d
echo "jarvis-inference deployed: http://127.0.0.1:${INFERENCE_PORT:-8080}"
