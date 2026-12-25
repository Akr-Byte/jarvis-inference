# Independent component builds

The gateway, llama.cpp runtime and stable-diffusion.cpp runtime have independent
build and release lifecycles. The two canonical deployment profiles are:

- `docker-compose.lightweight.yml` + `./deploy-lightweight.sh`: constrained
  small-model deployment with chat, embeddings and exclusive/on-demand SDXL.
- `docker-compose.yml` + `./deploy-full.sh`: full service topology with
  chat, embeddings, SDXL, opt-in MoE/audio/video capabilities, and the optional Ollama backend.

Engine images are based on upstream artifacts and include only the Jarvis
launcher/configuration layer. Model weights are never baked into images.

## Routine lightweight update

```bash
./deploy-lightweight.sh
```

For image generation on the constrained host:

```bash
./deploy-lightweight.sh --image-generation
./deploy-lightweight.sh --text
```

## Full deployment and optional engines

```bash
./deploy-full.sh
./deploy-full.sh --with-image-generation --with-moe --with-audio --with-video
```

The full deployment script validates the Compose configuration, pulls the
published llama runtime, builds the gateway, and starts enabled services.
Keep optional profiles disabled unless the host has sufficient resources.
