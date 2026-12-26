#!/usr/bin/env bash
# Host-side recovery for running, unhealthy containers in this Compose project.
# Run from a host systemd timer; never starts intentionally stopped services.
set -Eeuo pipefail
project="${JARVIS_COMPOSE_PROJECT:-jarvis-inference}"
command -v docker >/dev/null
while IFS= read -r id; do
  [[ -n "$id" ]] || continue
  echo "Restarting unhealthy container $id"
  docker restart --time 30 "$id"
done < <(docker ps --filter "label=com.docker.compose.project=$project" --filter health=unhealthy --format '{{.ID}}')
