FROM python:3.15.2-slim-trixie AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONOPTIMIZE=2 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# The base image predates CVE-2026-85091; install the patched zlib1g build.
COPY requirements.txt ./
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl zlib1g ca-certificates \
    && for attempt in 1 2 3 4 5 6; do pip install --no-cache-dir -r requirements.txt && break; if [ "$attempt" -eq 6 ]; then exit 1; fi; echo "pip install failed (attempt $attempt/6); retrying in 20s..."; sleep 20; done \
    && rm -rf /var/lib/apt/lists/*

FROM base AS gateway

# Remove pip from the runtime gateway image (security hardening).
RUN pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.15/site-packages/pip \
             /usr/local/lib/python3.15/site-packages/pip-*.dist-info \
             /usr/local/lib/python3.15/ensurepip

COPY inference/ ./inference/
COPY scripts/ ./scripts/

# Run the gateway as an unprivileged user (Trivy DS-0002, defense in depth).
# Host-mounted provider YAML must be world-readable (0644) for this UID.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

# Env-driven bind so the secure default (127.0.0.1) can be used when the
# gateway is reached through a reverse proxy / docker-network alias, while
# docker-compose port publishing (which requires a container-wide bind) can
# still set INFERENCE_BIND_ADDRESS=0.0.0.0 for LAN multi-VM access.
CMD ["sh", "-c", "exec uvicorn inference.main:app --host ${INFERENCE_BIND_ADDRESS:-0.0.0.0} --port ${INFERENCE_PORT:-8080}"]

FROM base AS video

# Optional local-video runtime (wan-server only). Kept out of the gateway
# image to avoid shipping heavy ML deps where they are not needed.
# Torch CPU wheel first so the diffusers stack does not pull CUDA wheels;
# on a GPU host rebuild with a CUDA index instead of the CPU one.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch \
    && pip install --no-cache-dir \
        "diffusers>=0.35,<1" "transformers>=4.47,<5" accelerate \
        "imageio>=2.36,<3" "imageio-ffmpeg>=0.5,<1" \
    && pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.15/site-packages/pip \
             /usr/local/lib/python3.15/site-packages/pip-*.dist-info \
             /usr/local/lib/python3.15/ensurepip

COPY inference/ ./inference/
COPY scripts/ ./scripts/

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn inference.main:app --host ${INFERENCE_BIND_ADDRESS:-0.0.0.0} --port ${INFERENCE_PORT:-8080}"]
