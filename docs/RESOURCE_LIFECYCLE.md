# Resource lifecycle and recovery

## Shared admission

Send chat, embeddings, image generation and OCR through the gateway to share
its bounded queue and global concurrency slots. OCR accepts multipart
`POST /v1/ocr` with a `file` field and a `lang` form field (default `eng`)
and the gateway bearer token.
The gateway forwards to the OCR sidecar using OCR_API_KEY if configured.
The sidecar remains independently available; direct calls bypass gateway
admission. Direct calls to any engine also bypass gateway limits.

The lightweight deployment's image-generation mode stops the text, embedding,
OCR and gateway containers before starting SDXL. Use the deployment script to
switch modes; the gateway cannot coordinate requests while it is stopped.

## Optional llama.cpp idle sleep

Set `LLAMACPP_SLEEP_IDLE_SECONDS` to a positive number to request upstream
idle sleep for the small chat server; `EMBEDDING_SLEEP_IDLE_SECONDS` applies
to the dedicated embedding server. Default 0 leaves behavior unchanged. The
entrypoint checks for `--sleep-idle-seconds` in the installed llama-server
help and warns if unsupported. Verify support and actual memory reclamation
with the image version you deploy. A subsequent request may incur cold-start
latency. Health probes and upstream version behavior can affect idle sleep.

## Optional host recovery

Docker's restart policy handles exited processes, not running containers
marked unhealthy. `scripts/recover-unhealthy.sh` restarts only unhealthy,
running containers belonging to the `jarvis-inference` Compose project.
It does not start stopped services or change the selected mode. Set
`JARVIS_COMPOSE_PROJECT` if using a different project name.

Run it manually first, then optionally schedule it with a host systemd timer
or cron every five minutes under an account with Docker access. For example,
in the repository directory:

```bash
bash scripts/recover-unhealthy.sh
```

The recovery script requires host Docker access. It is not installed or
enabled by the deployment scripts. Docker health checks must be configured
for a service to be covered. Review logs if a service repeatedly fails.

## Boundaries

The gateway's scheduler limits admitted requests, not total host RAM across
independent containers. Compose memory limits and exclusive lightweight
image mode remain the primary host resource controls. Idle sleep depends on
the upstream engine; SDXL still loads when its container starts. Optional
ONNX/OpenVINO support is for embeddings, not chat or SDXL.

### Install the optional recovery timer

On the Docker host, edit the checkout path in `ops/jarvis-recovery.service`,
then install and enable the timer (requires administrator access):

```bash
sudo install -m 644 ops/jarvis-recovery.service /etc/systemd/system/
sudo install -m 644 ops/jarvis-recovery.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now jarvis-recovery.timer
systemctl list-timers jarvis-recovery.timer
```

The timer runs every five minutes. It is not enabled automatically. To stop
recovery, disable the timer. The service runs with host Docker privileges.
