FROM python:3.15.2-slim-trixie@sha256:65a65fc7b30b06cb6df4930fd4650697cb23f4c2698ab81fc87e4b031bc36928

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONOPTIMIZE=2 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# The pinned base image predates CVE-2026-85091; install the patched zlib1g build.
COPY requirements.txt ./
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl zlib1g ca-certificates \
    && for attempt in 1 2 3 4 5 6; do pip install --no-cache-dir -r requirements.txt && break; if [ "$attempt" -eq 6 ]; then exit 1; fi; echo "pip install failed (attempt $attempt/6); retrying in 20s..."; sleep 20; done \
    && rm -rf /var/lib/apt/lists/* \
             /usr/local/lib/python3.15/site-packages/pip \
             /usr/local/lib/python3.15/site-packages/pip-*.dist-info \
             /usr/local/lib/python3.15/ensurepip

COPY inference/ ./inference/

# Run the gateway as an unprivileged user (Trivy DS-0002, defense in depth).
# Host-mounted provider YAML must be world-readable (0644) for this UID.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

CMD ["uvicorn", "inference.main:app", "--host", "0.0.0.0", "--port", "8080"]
