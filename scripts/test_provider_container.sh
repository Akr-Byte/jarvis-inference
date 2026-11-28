#!/usr/bin/env bash
# Boot the real gateway image with a mounted provider YAML and verify the
# provider-aware endpoints. No external network service is required: the
# providers are deliberately optional and unreachable.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${PROVIDER_SMOKE_IMAGE:-jarvis-inference:provider-smoke}"
NAME="${PROVIDER_SMOKE_NAME:-jarvis-provider-smoke-$$}"
PORT="${PROVIDER_SMOKE_PORT:-18080}"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/jarvis-provider-smoke.XXXXXX")"

cleanup() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  rm -rf "$TMP"
}
trap cleanup EXIT

cat >"$TMP/providers.yaml" <<'YAML'
providers:
  local:
    type: ollama
    base_url: http://127.0.0.1:11434
    required: false
  remote:
    type: openai
    base_url: http://127.0.0.1:9/v1
    required: false
models:
  smoke-chat:
    provider: local
    upstream_model: smoke-chat
  smoke-embed:
    provider: remote
    upstream_model: smoke-embed
    capabilities: [embeddings]
embedding_model: smoke-embed
YAML
# Match the documented host permission: config is world-readable, secrets are not.
chmod 0644 "$TMP/providers.yaml"
[[ "$(stat -c '%a' "$TMP/providers.yaml")" == "644" ]]

docker build -f "$ROOT/Dockerfile" -t "$IMAGE" "$ROOT" >/dev/null
docker run -d \
  --name "$NAME" \
  --user appuser \
  --read-only \
  --tmpfs /tmp:size=128m,noexec,nosuid \
  -v "$TMP/providers.yaml:/etc/jarvis/providers.yaml:ro" \
  -e INFERENCE_PROVIDERS_CONFIG=/etc/jarvis/providers.yaml \
  -e INFERENCE_ALLOW_INSECURE_NO_AUTH=true \
  -p "127.0.0.1:${PORT}:8080" \
  "$IMAGE" >/dev/null

ready=0
for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [[ "$ready" -ne 1 ]]; then
  echo "gateway did not become healthy" >&2
  docker logs "$NAME" >&2
  exit 1
fi

# Verify the image's application user (not root) can read the mounted YAML.
app_uid="$(docker exec "$NAME" id -u)"
[[ "$app_uid" == "10001" ]]
docker exec --user "$app_uid" "$NAME" sh -c \
  'test -r /etc/jarvis/providers.yaml && head -n 1 /etc/jarvis/providers.yaml >/dev/null'

curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null
curl -fsS "http://127.0.0.1:${PORT}/ready" >/dev/null
models="$(curl -fsS "http://127.0.0.1:${PORT}/v1/models")"
providers="$(curl -fsS "http://127.0.0.1:${PORT}/v1/providers")"

MODELS_JSON="$models" PROVIDERS_JSON="$providers" python - <<'PY'
import json
import os

models = json.loads(os.environ["MODELS_JSON"])
providers = json.loads(os.environ["PROVIDERS_JSON"])
ids = {item["id"] for item in models["data"]}
assert ids == {"smoke-chat", "smoke-embed"}, ids
by_id = {item["id"]: item for item in models["data"]}
assert by_id["smoke-embed"]["capabilities"] == ["embeddings"], by_id
assert by_id["smoke-chat"]["provider"] == "local", by_id
assert set(providers["providers"]) == {"local", "remote"}, providers
assert providers["providers"]["local"]["required"] is False
assert providers["providers"]["remote"]["required"] is False
PY

echo "provider-config container smoke test passed"
