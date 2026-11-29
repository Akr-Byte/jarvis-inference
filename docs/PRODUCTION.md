# Production deployment

## Dedicated inference VM

Recommended CPU-only profile:

- 8 vCPU
- 56 GiB RAM
- llama-server: `LLAMACPP_THREADS` CPU / `MEMORY_BUDGET_GB` RAM
- Gateway: `INFERENCE_CPUS` CPU / `INFERENCE_MEMORY_LIMIT` RAM
- SSD-backed `MODEL_DIRECTORY` mount containing the production GGUF
- One active generation and one loaded model

## Install

```bash
git clone https://github.com/Akr-Byte/jarvis-inference.git
cd jarvis-inference
cp .env.example .env
mkdir -p ~/models/qwen3-benchmark
cp /path/to/Qwen3-30B-A3B-Q6_K.gguf ~/models/qwen3-benchmark/
```

For cross-VM access:

```env
INFERENCE_BIND_ADDRESS=0.0.0.0
INFERENCE_API_KEY=<long-random-secret>
INFERENCE_ALLOW_INSECURE_NO_AUTH=false
```

Restrict TCP 8080 to the private network or trusted client IPs. The llama-server port 8081 is bound
to loopback because it has no authentication; do not publish it on a public interface.

Run:

```bash
bash scripts/install.sh
```

The installer validates the deployment, checks for a mounted GGUF, builds the gateway and
llama-server image, starts both services, waits for readiness, and runs smoke checks. Set a non-empty
`INFERENCE_API_KEY` before deploying; the service refuses startup without one unless the explicit
development-only override is enabled.

## Multi-provider deployment

`scripts/install.sh` validates the legacy llama.cpp stack and does not apply to the provider
override. For local llama.cpp plus a remote OpenAI-compatible provider:

```bash
cp .env.example .env
cp config/providers.example.yaml config/providers.yaml
chmod 600 .env
chmod 644 config/providers.yaml
# Set INFERENCE_API_KEY and OPENAI_API_KEY in .env, then edit model IDs in providers.yaml.
docker compose -f docker-compose.yml -f docker-compose.providers.yml up -d --build
```

Providers with `type: anthropic` and `type: gemini` use native Messages/`generateContent`
adapters instead of the OpenAI-compatible surface. They still read credentials from
`api_key_env`/`api_key_file`, expose chat/streaming routes through the same `/v1` API, and
translate tool calls and token usage into OpenAI-shaped responses. Embeddings are not
supported by these native adapters; route embedding models to an OpenAI-compatible provider.

`docker-compose.providers.yml` mounts the host YAML read-only at
`/etc/jarvis/providers.yaml`. The gateway runs as UID 10001, so the mounted file must remain
world-readable (`0644`); a `0600` file owned by the host user is not readable in the container.
The gateway fails closed if the configured file is missing, unreadable, or invalid. Keep secrets in
`.env`, environment injection, or a read-only secret mount — never in the provider document.

Readiness policy:

- Required providers (`required: true`, the default) gate `/ready`. Optional providers (explicit
  `required: false`) never gate it: `/ready` returns HTTP 200 with `"status": "ready"` and
  `"degraded": true` when only optional providers are unhealthy, have open circuits, or are
  missing upstream models. Their names appear in `optional_unhealthy_providers` and their routes
  in `unavailable_models`; `unhealthy_providers`, `missing_models`, and a 503 response are used
  only for required providers.
- A required route is usable when its primary provider is healthy, its upstream model appears in
  the provider catalog, its circuit is closed, or a capability-compatible fallback is usable.
  An optional route is never a gate, but it is still listed in `unavailable_models` when unusable.
  Invalid fallbacks (for example chat to an embeddings-only model) are rejected at startup.
- `/v1/models` lists all configured routes, including optional and embedding-only ones, regardless
  of current runtime availability. `/v1/providers` exposes the `required` flag for each provider.
- Only explicit pre-generation failures fall back. Timeouts, ambiguous generation errors, and
  streams are never replayed to a fallback.
- `connect_timeout_seconds` is applied to all provider types; `timeout_seconds` bounds complete
  requests.

Verification:

```bash
bash scripts/test_provider_container.sh
curl -fsS http://127.0.0.1:8080/ready
curl -fsS -H "Authorization: Bearer $INFERENCE_API_KEY" http://127.0.0.1:8080/v1/models
curl -fsS -H "Authorization: Bearer $INFERENCE_API_KEY" http://127.0.0.1:8080/v1/providers
```

For a manual remote-endpoint smoke test, call the configured upstream with its own key, then call
the gateway with `INFERENCE_API_KEY` and the public model ID; response bodies and logs must never
contain either secret.

### Dedicated embedding engine (opt-in)

The default profile serves chat and embeddings from `qwen3-30b-a3b-q6`. If embedding volume grows,
keep that chat default and add a second, small llama.cpp engine:

```bash
cp config/providers.nomic-embeddings.example.yaml config/providers.yaml
chmod 644 config/providers.yaml
# Set NOMIC_EMBEDDING_GGUF in .env to a GGUF path inside /models.
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml up -d --build
```

The overlay publishes the unauthenticated embedding engine on loopback port 8082 only and marks it
optional, so `/ready` degrades rather than failing when it is unavailable. Verify with
`curl -fsS http://127.0.0.1:8080/ready` and an embeddings request for `nomic-embed-text`. Removing
the overlay and `INFERENCE_PROVIDERS_CONFIG` restores the shared-model default.

## Operations

```bash
docker compose ps
docker compose logs --tail=100 jarvis-inference
docker compose logs --tail=100 llama-server
docker compose restart jarvis-inference
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/ready
```

Upgrade:

```bash
git pull --ff-only
bash scripts/install.sh
```

Mounted GGUF files are preserved across image rebuilds. The standalone Ollama profile remains
available through `docker-compose.ollama.yml`.

## Resource policy

| Resource | Production budget |
| --- | ---: |
| VM CPU | 8 vCPU |
| VM RAM | 56 GiB |
| llama-server CPU | `LLAMACPP_THREADS` (quota from Compose `cpus`) |
| llama-server RAM | `MEMORY_BUDGET_GB` (Compose `mem_limit`) |
| Gateway CPU | `INFERENCE_CPUS` |
| Gateway RAM | `INFERENCE_MEMORY_LIMIT` |
| Generation concurrency | `MAX_CONCURRENT_REQUESTS` (default 4; the single engine slot pipelines queued requests) |
| Queue | `MAX_QUEUE_SIZE` |
| Loaded models | 1 |
| Per-slot context | `MAX_CONTEXT_LENGTH` (262144 with YaRN for the default GGUF) |
| Total engine context | `MAX_CONTEXT_LENGTH * LLAMACPP_PARALLEL` |

## Model integrity

`models/manifest.yaml` records production model identities and reviewed digests. The default
`qwen3-30b-a3b-q6` entry pins the Q6_K GGUF SHA-256. Do not silently change a recorded digest.

The installer verifies that at least one GGUF is mounted but never replaces model files. Model
digest changes should be reviewed separately before updating the manifest.

## Security

- Loopback binding is the default.
- Remote binding is explicit.
- Startup fails closed if `INFERENCE_API_KEY` is empty, unless `INFERENCE_ALLOW_INSECURE_NO_AUTH=true` is explicitly selected for isolated local development.
- Remote deployments require API-key authentication.
- llama-server port 8081 is published on loopback only; it has no authentication.
- The gateway is the only authenticated client entry point.
- Both containers run with no-new-privileges; the gateway is read-only.
- Container images are pinned by digest.
- Keep port 8080 private and do not expose metrics publicly.
