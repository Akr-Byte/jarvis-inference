# Disaster recovery

The repository is the deployment source of truth. Model weights live on the host
`MODEL_DIRECTORY` (mounted read-only into containers) and should be on persistent storage.

## Rebuild the VM

1. Install Docker Engine + Compose v2, curl and git.
2. Clone the repository.
3. Restore `.env` (mode `0600`) and `config/providers.yaml` (mode `0644`).
4. Restore or re-download model files under `MODEL_DIRECTORY`.
5. Deploy the appropriate profile:

```bash
# Lightweight (2 vCPU / 8 GiB reference VM)
export MODEL_DIRECTORY="$HOME/models"
./deploy-lightweight.sh

# Full host
export MODEL_DIRECTORY="$HOME/models"
./deploy-full.sh
```

## Verify

```bash
docker compose -f docker-compose.lightweight.yml ps
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/ready
curl -fsS http://127.0.0.1:8096/health
```

Use `docker-compose.yml` instead of `docker-compose.lightweight.yml` for the full deployment.

For a remote client, verify the published bind address, firewall rules and API-key authentication.

## Important

- Back up `.env` separately and keep it out of Git. It contains API keys.
- Keep `config/providers.yaml` free of secrets; credentials belong in env/secret files.
- Model artifacts should be reviewed (checksums/source) before accepting replacements during recovery.
