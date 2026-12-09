FROM python:3.15.2-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONOPTIMIZE=2

# Ollama requires these runtime dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Run the service as an unprivileged user (Trivy DS-0002, defense in depth).
RUN useradd --create-home --uid 10001 appuser
USER appuser

# Ollama will be installed and configured at runtime
# The entrypoint sets up the ollama service
CMD ["ollama", "serve"]

EXPOSE 11434

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD curl -f http://127.0.0.1:11434/api/tags || exit 1