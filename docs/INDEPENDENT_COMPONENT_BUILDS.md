# Independent builds and upstream inference engines

Jarvis Inference owns the gateway, orchestration, security policy, queues and
provider integrations. It should not rebuild upstream inference engines when
we have no engine-specific patch to maintain.

## Default: consume official upstream images

| Component | Default image | What Akr-Byte maintains |
|---|---|---|
| Gateway | Akr-Byte `jarvis-inference` image | API, routing, auth, queues, model registry and integrations |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server` | Thin launcher that maps Jarvis environment settings to upstream CLI flags |
| stable-diffusion.cpp | `jarvis-sd-server:upstream` (Akr-Byte packaging of the official upstream CPU release binary) | Thin launcher for model path, bind address, CORS and API-key enforcement |
| Model weights | Host-mounted model directory | Download, checksum, permissions and lifecycle |

The upstream llama.cpp server image contains `/app/llama-server`. The
upstream stable-diffusion.cpp project publishes a CPU Linux release archive,
but its documented GHCR image reference is not currently pullable and its
published container variants do not provide a CPU image. We therefore package
the official Ubuntu 24.04 x86-64 release archive into a small Akr-Byte runtime
image. This downloads the prebuilt binary; it does not compile the C++ engine.
The SD server supports the Stable Diffusion WebUI-compatible
`/sdapi/v1/txt2img` endpoint and API-key authentication. Our launchers preserve
the existing environment-variable contract.

The llama image can be overridden with `LLAMA_CPP_IMAGE`. The SD binary
release is pinned by `SD_CPP_RELEASE_TAG`, `SD_CPP_RELEASE_ASSET` and
`SD_CPP_RELEASE_SHA256` build args. Update all three together when adopting a
newer upstream release; the Dockerfile verifies the SHA-256 before extraction.

## Routine deployment

Pull upstream engine images and build only the Akr-Byte gateway when its source
or dependencies change:

```bash
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml pull llama-small-server llama-embed-server
# Optional engines are pulled only when their profiles are enabled.
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml --profile moe pull llama-moe-server
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml --profile image-generation pull sd-server
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml build jarvis-inference
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml up -d
```

The `sd-server` service remains behind the `image-generation` profile.
Starting it explicitly:

```bash
docker compose --profile image-generation up -d sd-server
```

For the newsroom VM:

```bash
docker compose -f docker-compose.newsroom-vm.yml pull llama-small-server llama-embed-server
# Optional; only when image generation is needed:
docker compose -f docker-compose.newsroom-vm.yml --profile image-generation build sd-server
docker compose -f docker-compose.newsroom-vm.yml build jarvis-inference
docker compose -f docker-compose.newsroom-vm.yml up -d
```

Enable image generation only when needed:

```bash
docker compose -f docker-compose.newsroom-vm.yml --profile image-generation up -d sd-server
```

The newsroom VM is CPU-only and resource-constrained. Keep image generation
exclusive/on-demand; do not run SDXL-Turbo alongside heavy LLM inference on
the 8 GiB VM.

## Custom engine builds: explicit opt-in

The source Dockerfiles are retained for cases where Akr-Byte carries a patch,
needs a non-upstream build option, or must validate a candidate engine change.
They are not used by default.

Use the custom overlay with the normal deployment:

```bash
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml -f docker-compose.custom-engines.yml build
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml -f docker-compose.custom-engines.yml up -d
```

For the newsroom VM:

```bash
docker compose -f docker-compose.newsroom-vm.yml -f docker-compose.newsroom-custom-engines.yml build
docker compose -f docker-compose.newsroom-vm.yml -f docker-compose.newsroom-custom-engines.yml up -d
```

Build the profile-gated custom SD image only when required:

```bash
docker compose -f docker-compose.newsroom-vm.yml -f docker-compose.newsroom-custom-engines.yml --profile image-generation build sd-server
```

Custom builds are intentionally separate from the upstream image-validation
workflows. If an engine patch is introduced, document its upstream base
revision, rationale, compatibility tests and upgrade path.

## CI boundaries

- General CI validates gateway code and unit/integration tests; it does not
  compile inference engines.
- `llama-build.yml` pulls the official llama.cpp server image and checks the
  binary and launcher syntax.
- `sd-build.yml` pulls the official stable-diffusion.cpp image and checks the
  server CLI options used by our launcher.
- Both engine workflows run only when their launcher/module or Compose wiring
  changes, plus weekly and manual validation.
- Model weights are mounted from the host and are never baked into images.

## Targeted operations

| Change | Operation |
|---|---|
| Gateway code/dependencies | `docker compose build jarvis-inference` |
| Upstream llama.cpp update | Change `LLAMA_CPP_IMAGE`, then pull and run engine validation |
| Upstream SD.cpp update | Update `SD_CPP_RELEASE_TAG` and `SD_CPP_RELEASE_ASSET`, then build and run engine validation |
| Custom llama.cpp patch | Use the custom overlay and `modules/llama/Dockerfile` |
| Custom SD.cpp patch | Use the custom overlay and `modules/stable-diffusion/Dockerfile` |

Avoid blanket `docker compose up --build` in routine deployments. Pull
upstream images and build only Akr-Byte-owned components that actually changed.
