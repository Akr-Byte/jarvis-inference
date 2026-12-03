#!/usr/bin/env bash
# Build the jarvis-inference image (individually deployable).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
docker compose build "${@}"
