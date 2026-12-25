#!/bin/sh
set -eu
# Fail closed: sd-server has no auth unless SD_SERVER_API_KEY is set, and the
# compose port publish is all-interfaces — an unset key would let anyone on
# the LAN burn 6 CPUs per image. SD_ALLOW_NO_AUTH=1 is the explicit escape
# hatch for trusted loopback/LAN-only deployments.
if [ -z "${SD_SERVER_API_KEY:-}" ] && [ "${SD_ALLOW_NO_AUTH:-}" != "1" ]; then
  echo "error: SD_SERVER_API_KEY is required (or set SD_ALLOW_NO_AUTH=1 for trusted deployments)" >&2
  exit 78
fi
set -- sd-server -m "${SD_MODEL:-/models/stable-diffusion/sdxl_turbo-q4_0.gguf}" -t "${SD_THREADS:-6}" --listen-port 8080 --listen-ip 0.0.0.0 --cors-origins "${SD_CORS_ORIGINS:-http://host.docker.internal:8095}"
if [ -n "${SD_SERVER_API_KEY:-}" ]; then
  set -- "$@" --api-key "$SD_SERVER_API_KEY"
fi
exec "$@"
