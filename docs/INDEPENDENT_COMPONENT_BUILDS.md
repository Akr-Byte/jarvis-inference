# Building Jarvis Inference components independently

Jarvis Inference is composed of separate runtime images. Build only the component whose source changed; do not use a blanket `docker compose up --build` for routine gateway deployments.

## Components and build boundaries

| Component | Build context | Expensive work | CI workflow |
|---|---|---|---|
| Gateway | repository root, `Dockerfile`, target `gateway` | Python dependencies and gateway source | `ci.yml` gateway smoke test; `release.yml` release image |
| llama.cpp | `modules/llama` | Downloads a pinned upstream prebuilt llama.cpp binary and packages its entrypoint | `llama-build.yml`, only when `modules/llama/**` changes |
| Stable Diffusion | `modules/stable-diffusion` | Compiles stable-diffusion.cpp and submodules with CMake | `sd-build.yml`, only when `modules/stable-diffusion/**` changes |
| Whisper.cpp | `modules/whisper-server` | Independent optional engine build | Build only when that service/module is selected |
| TTS / WAN | their own module or gateway video target | Independent optional dependencies | Build only when that feature is selected |

The Stable Diffusion C++ build is intentionally not part of gateway CI. It already has a dedicated path-filtered workflow; this change preserves that boundary and makes it explicit in Compose.

## Routine deployment

For the normal gateway + llama chat/embedding stack:

```bash
# Build only the gateway image after gateway code/dependency changes.
docker compose build jarvis-inference

# Start the normal services. No image-generation profile is enabled.
docker compose up -d
```

The first deployment still needs the llama engine image. Build it explicitly once, or when `modules/llama` changes:

```bash
docker compose build llama-small-server llama-embed-server
```

For a larger host using the optional MoE llama service:

```bash
docker compose --profile moe build llama-moe-server
```

## Image generation: explicit opt-in

The `sd-server` service is behind the `image-generation` Compose profile in both the standard and newsroom Compose files. Normal `docker compose up -d` and routine `docker compose up --build` do not include it.

Build SD separately, only when its Dockerfile, pinned stable-diffusion.cpp commit, or entrypoint changes:

```bash
docker compose --profile image-generation build sd-server
```

Start it when image generation is actually required:

```bash
docker compose --profile image-generation up -d sd-server
```

Stop it when the image-generation workload is complete:

```bash
docker compose --profile image-generation stop sd-server
```

For the 8 GiB / 2-vCPU CPU-only newsroom VM, image generation is an exclusive on-demand workload. Stop the chat/embedding services before starting SDXL Turbo; do not run both workloads concurrently. See [NEWSROOM_VM_DEPLOYMENT.md](NEWSROOM_VM_DEPLOYMENT.md).

## Build only what changed

| Change | Command |
|---|---|
| Gateway Python/API code | `docker compose build jarvis-inference` |
| llama entrypoint or engine version | `docker compose build llama-small-server llama-embed-server` |
| Stable Diffusion engine | `docker compose --profile image-generation build sd-server` |
| All components intentionally | `docker compose build` |

Avoid `docker compose up --build` as the default command: it asks Compose to rebuild every selected service that has a build definition. Use targeted `docker compose build <service>` commands and then `docker compose up -d <service>`.

## CI behavior

- Gateway CI remains focused on lint, tests, and a gateway-only container smoke test.
- `llama-build.yml` runs only for changes under `modules/llama/**`, weekly, or manually.
- `sd-build.yml` runs only for changes under `modules/stable-diffusion/**`, weekly, or manually.
- The dedicated engine workflows validate their binaries independently. They do not block unrelated gateway-only pull requests with C++ engine compilation.

This is build-time separation, not a change to runtime APIs or model storage. Model weights remain mounted from the host and are not baked into any engine image.
