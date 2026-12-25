#!/bin/sh
set -eu

# Fail closed: upstream sd-server enforces the key passed with --api-key.
# Keep the explicit no-auth escape hatch for trusted loopback-only setups.
if [ -z "${SD_SERVER_API_KEY:-}" ] && [ "${SD_ALLOW_NO_AUTH:-}" != "1" ]; then
  echo "error: SD_SERVER_API_KEY is required (or set SD_ALLOW_NO_AUTH=1 for trusted deployments)" >&2
  exit 78
fi

cors_origins="${SD_CORS_ORIGINS:-${SD_CORS_ORIGIN:-http://host.docker.internal:8095,http://sd-server:8080}}"
set -- /usr/local/bin/sd-server \
  -m "${SD_MODEL:-/models/stable-diffusion/sdxl_turbo-q4_0.gguf}" \
  -t "${SD_THREADS:-6}" \
  --listen-port 8080 \
  --listen-ip 0.0.0.0 \
  --cors-origins "$cors_origins"

if [ -n "${SD_SERVER_API_KEY:-}" ]; then
  set -- "$@" --api-key "$SD_SERVER_API_KEY"
fi

exec "$@"
