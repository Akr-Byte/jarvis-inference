#!/usr/bin/env bash
# Install Python packages with retries, to ride out PyPI propagation lag
# for just-released pins (e.g. jarvis-agent-core bumps merge minutes
# before every consumer CI installs them; one missing version otherwise
# fails every install-dependent job at once).
#
# Usage: bash scripts/ci_pip_install.sh <pip-install-args...>
# Env: CI_PIP_ATTEMPTS (default 8), CI_PIP_DELAY_SECONDS (default 20)
set -u

attempts="${CI_PIP_ATTEMPTS:-8}"
delay="${CI_PIP_DELAY_SECONDS:-20}"

for attempt in $(seq 1 "$attempts"); do
  if python -m pip install "$@"; then
    exit 0
  fi
  if [ "$attempt" -lt "$attempts" ]; then
    echo "pip install failed (attempt ${attempt}/${attempts}); retrying in ${delay}s..." >&2
    sleep "$delay"
  fi
done

echo "pip install failed after ${attempts} attempts: $*" >&2
exit 1
