#!/bin/sh
set -eu
set -- sd-server -m /models/stable-diffusion/sdxl_turbo-q4_0.gguf -t 6 --listen-port 8080 --listen-ip 0.0.0.0
if [ -n "${SD_SERVER_API_KEY:-}" ]; then
  set -- "$@" --api-key "$SD_SERVER_API_KEY"
fi
exec "$@"
