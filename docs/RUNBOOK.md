# Runbook

## Health

From the inference VM:

```bash
docker compose -f docker-compose.yml ps
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/ready
```

From a client VM:

```bash
curl http://<INFERENCE_IP>:8080/ready
```

## Restart

Restart only the gateway when the application is unhealthy:

```bash
docker compose -f docker-compose.yml restart jarvis-inference
```

Restart the engine when llama-small-server is unhealthy:

```bash
docker compose -f docker-compose.yml restart llama-small-server
```

Restart both services:

```bash
docker compose -f docker-compose.yml restart llama-small-server jarvis-inference
```

## llama.cpp engine and model switching

The default Compose profile runs llama-small-server in its own container. The binary is installed in the
image; only the host `MODEL_DIRECTORY` (default `./models`, `~/models` in the shipped `.env`) is
mounted into the container as `/models:ro`. Check the engine and gateway:

```bash
docker compose -f docker-compose.yml ps
curl -sS http://127.0.0.1:8081/health
curl -sS http://127.0.0.1:8080/ready
docker compose -f docker-compose.yml logs --tail=100 llama-small-server
```

`llama-small-server` loads exactly one GGUF when its process starts. The gateway lifecycle endpoints
(`/v1/models/{id}/load` and `/unload`) are disabled in this profile because `LLAMACPP_MANAGED=false`
is set for the gateway, so **changing models requires restarting the engine container**. The
gateway normally does not need a restart as long as the public alias stays the same.

1. Put the new GGUF in the host `MODEL_DIRECTORY`:

   ```bash
   cp /path/to/new-model.gguf ~/models/qwen3.5-9b/
   ```

2. Pin the file when several GGUFs are mounted. Compose forwards `LLAMA_MODEL`; otherwise the
   entrypoint selects the first path in sorted order and warns:

   ```bash
   export LLAMA_MODEL=/models/qwen3.5-9b/new-model.gguf
   ```

3. Recreate the engine, then verify:

   ```bash
   docker compose -f docker-compose.yml up -d --force-recreate llama-small-server
   curl -sS http://127.0.0.1:8081/health
   curl -sS http://127.0.0.1:8080/ready
   ```

If the alias also changes, update `LLAMACPP_ALIAS` in `.env`
and recreate both services. The shipped default is `qwen3.5-9b`.

```bash
docker compose -f docker-compose.yml up -d --force-recreate llama-small-server jarvis-inference
```

Native managed mode is still available for workstation deployments that enable
`LLAMACPP_MANAGED` in `inference/config.py` (it is not read from the environment) and let the
gateway supervise its own llama-small-server child. In that mode the
authenticated `/v1/runtime/status`, `/v1/runtime/capabilities` and model load/unload endpoints can
switch among configured `LLAMACPP_MODEL_MAP` profiles without restarting the gateway.

## Performance verification

Tuning only counts if it improves the deployed profile. Run the benchmark before and after a change:

```bash
bash scripts/benchmark.sh
```

It uses the runtime default model (`LLAMACPP_ALIAS`) from `.env` and reports median total latency, time to first token and decode
tokens/s. For candidate thread/slot changes, run `CONCURRENCY=4 REQUESTS=8 bash scripts/benchmark.sh`
and compare wall time, p95 time-to-first-token and aggregate output tokens/s against the baseline.
The measured baseline is 8 threads / 1 slot / gateway concurrency 4; 12-thread and 2-slot candidates
regressed both p95 TTFT and aggregate throughput. Useful engine-side checks:

```bash
# llama-small-server Prometheus metrics are enabled by LLAMACPP_METRICS=true.
curl -sS http://127.0.0.1:8081/metrics | grep -E 'llama:|cache|prompt|tokens' | head -50

# Effective runtime flags in the container process list.
docker compose -f docker-compose.yml exec llama-small-server ps -o args= -p 1
```

Compare `decode_tokens_per_s` after changing threads, draft models, KV quantization or cache reuse.
Keep `MAX_CONCURRENT_REQUESTS <= LLAMACPP_PARALLEL`; extra gateway concurrency only queues inside
llama-small-server. Quantized KV types (`q8_0`, `q4_0`, ...) require flash attention; the container
entrypoint enables it automatically and skips unsupported flags with a warning.

## Update

```bash
git pull --ff-only
./deploy-full.sh
```

The installer rebuilds the gateway and llama-small-server image. GGUF files in the host `MODEL_DIRECTORY`
are preserved.

## Networking

If clients receive connection refused, verify:

```bash
docker ps
hostname -I
```

The gateway must publish 8080 as `0.0.0.0:8080->8080/tcp` for cross-VM access. Set `INFERENCE_BIND_ADDRESS=0.0.0.0` in `.env`.

Keep the host firewall restricted to trusted private-network clients.

## Standard lifecycle

### Deploy from scratch

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
cp .env.example .env
chmod 600 .env
# copy at least one GGUF into ./models
cp /path/to/model.gguf models/
# edit .env; for cross-VM access set INFERENCE_BIND_ADDRESS=0.0.0.0 and a real INFERENCE_API_KEY
./deploy-full.sh
```

### Update and redeploy

```bash
cd ~/docker/jarvis-inference
git status
git pull --ff-only
./deploy-full.sh
```

The installer is the canonical redeployment path. It preserves GGUF files in the host
`MODEL_DIRECTORY`.

### Stop / start

```bash
docker compose stop
docker compose start
```

### Shutdown

```bash
docker compose down
```

This removes containers and the Compose network but keeps model data.

### Destructive cleanup

```bash
docker compose down -v
```

This removes named volumes. Mounted GGUF files under the host `MODEL_DIRECTORY` are host files and
are not removed; Ollama model volumes, if used separately, would be removed.

### Complete application removal

```bash
docker compose down -v
cd ..
rm -rf jarvis-inference
```

Only do this when retiring the VM/application. Preserve the production `.env` securely if recovery is required.

### Verify after reboot

```bash
docker compose -f docker-compose.yml ps
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/ready
```

If services did not start automatically:

```bash
docker compose -f docker-compose.yml up -d
```

## Audio engines (optional)

Speech and transcription engines are opt-in:

```bash
docker compose --profile audio up -d --build tts-server whisper-server jarvis-inference
```

Checks:

```bash
curl -sS http://127.0.0.1:8080/v1/inference/audio-status   # gateway view
curl -sS http://127.0.0.1:8097/health                     # tts-server
curl -sS http://127.0.0.1:8098/health                     # whisper-server
```

Common causes:

- **401 from an engine** - `TTS_SERVER_API_KEY` / `WHISPER_SERVER_API_KEY` in the
  gateway and engine environments do not match.
- **tts-server degraded** - neither espeak-ng nor a Piper model is available;
  the image ships espeak-ng, so check the container started correctly.
- **whisper-server degraded** - `WHISPER_MODEL_PATH` is unset or the model is
  not mounted under `~/models`.
- **502 from the gateway** - the engine container is not running or its URL is
  wrong; chat/embeddings are unaffected because audio providers are optional.

FFmpeg video composition is not part of this gateway; use the media production
service for that.

