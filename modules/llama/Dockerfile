# Jarvis launcher layered on the official upstream llama.cpp server image.
# No engine source compilation or custom engine patches are maintained here.
FROM ghcr.io/ggml-org/llama.cpp:server

COPY --chmod=0755 entrypoint.sh /opt/jarvis/entrypoint.sh
USER 10001:10001
ENTRYPOINT ["/bin/sh", "/opt/jarvis/entrypoint.sh"]
