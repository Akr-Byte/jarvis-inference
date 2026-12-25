# Independent inference runtime images

Jarvis Inference owns the API gateway, orchestration, authentication, queues,
provider integrations and the small amount of runtime glue required to launch
engines consistently. Upstream engines are consumed as artifacts; we do not
maintain duplicate engine source builds without a real patch to carry.

## Published images

| Component | Image | Build source |
|---|---|---|
| Gateway | `jarvis-inference` | Akr-Byte Python gateway Dockerfile |
| llama.cpp | `ghcr.io/akr-byte/jarvis-llama:main` | Official `ghcr.io/ggml-org/llama.cpp:server` plus the Jarvis launcher |
| stable-diffusion.cpp | `ghcr.io/akr-byte/jarvis-sd:main` | Official, checksum-pinned Ubuntu 24.04 CPU release archive plus the Jarvis launcher |

The two engine workflows publish both a moving `:main` tag and an immutable
`:sha-<commit>` tag after changes land on `main`. For reproducible
deployments, set `JARVIS_LLAMA_IMAGE` and `JARVIS_SD_IMAGE` to immutable
SHA tags. Pulling `:main` is convenient for a single-host development setup.

Model weights are never baked into an image. Mount the model directory
read-only at `/models`; this keeps image size, model lifecycle and engine
release lifecycle independent.

## Build and deployment

Routine deployment pulls prebuilt engine images and builds only the gateway
when its source changes:

```bash
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml pull llama-small-server llama-embed-server
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml build jarvis-inference
docker compose -f docker-compose.yml -f docker-compose.nomic-embeddings.yml up -d
```

Newsroom VM:

```bash
docker compose -f docker-compose.newsroom-vm.yml pull llama-small-server llama-embed-server
docker compose -f docker-compose.newsroom-vm.yml build jarvis-inference
docker compose -f docker-compose.newsroom-vm.yml up -d
```

Stable Diffusion remains opt-in behind the `image-generation` profile. Pull
and start it only when image generation is required:

```bash
docker compose -f docker-compose.newsroom-vm.yml --profile image-generation pull sd-server
docker compose -f docker-compose.newsroom-vm.yml --profile image-generation up -d sd-server
```

Do not bake GGUF, VAE, Whisper, TTS or video model weights into runtime
images. Keep them in a separately backed-up model directory. After the first
successful publication, set the GHCR packages to public if the VM should pull
without authentication; otherwise configure a read-only GHCR credential on
the VM.

## CI boundaries

- General CI tests and certifies the Python gateway; it does not compile
  llama.cpp or stable-diffusion.cpp.
- `llama-build.yml` builds the thin Jarvis llama image on PRs, validates the
  upstream binary, and publishes immutable + `:main` tags on main.
- `sd-build.yml` packages the pinned official CPU release, validates the
  launcher-compatible CLI, and publishes immutable + `:main` tags on main.
- Weekly/manual runs validate upstream artifact availability without
  publishing a new `:main` image.
- Model weights remain external to all images.

There are deliberately no custom-engine Compose overlays or duplicate
source-build Dockerfiles. If Akr-Byte later needs an engine patch, introduce
a dedicated fork/build pipeline with an explicit upstream revision, patch
rationale, compatibility tests and upgrade policy rather than silently
reintroducing a second default path.
