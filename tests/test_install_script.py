from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_deployment_scripts_do_not_remove_persistent_application_data() -> None:
    for name in ("deploy-full.sh", "deploy-lightweight.sh"):
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "docker compose down -v" not in content
        assert "docker rm -f" not in content
        assert 'cp config/providers.example.yaml config/providers.yaml' in content
        assert 'chmod 644 config/providers.yaml' in content


def test_deployment_scripts_validate_model_directory_and_api_key() -> None:
    for name in ("deploy-full.sh", "deploy-lightweight.sh"):
        content = (ROOT / name).read_text(encoding="utf-8")
        assert 'MODEL_DIRECTORY="${MODEL_DIRECTORY:-$HOME/models}"' in content
        assert 'must be an absolute path' in content
        assert 'INFERENCE_API_KEY' in content
        assert 'docker compose' in content
