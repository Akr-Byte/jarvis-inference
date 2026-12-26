from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_ocr_gateway_is_wired_in_both_profiles() -> None:
    for name in ("docker-compose.yml", "docker-compose.lightweight.yml"):
        compose = yaml.safe_load((ROOT / name).read_text())
        env = compose["services"]["jarvis-inference"]["environment"]
        assert env["OCR_SERVER_URL"] == "http://ocr-server:8080"
        assert "OCR_API_KEY" in env
    assert '"ocr",' in (ROOT / "inference/api/__init__.py").read_text()
    source = (ROOT / "inference/api/ocr.py").read_text()
    assert '@router.post("/v1/ocr")' in source
    assert "scheduler.admit_service_task" in source


def test_llama_idle_sleep_is_optional() -> None:
    entrypoint = (ROOT / "modules/llama/entrypoint.sh").read_text()
    assert "LLAMACPP_SLEEP_IDLE_SECONDS:-0" in entrypoint
    assert "add_valued --sleep-idle-seconds" in entrypoint
