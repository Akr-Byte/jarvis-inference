import re
import subprocess
from pathlib import Path

import yaml

from inference.provider_config import parse_provider_document

ROOT = Path(__file__).resolve().parents[1]


def _compose_default(value: str) -> str:
    """Read a Compose ${VAR:-default} without requiring environment variables."""
    match = re.fullmatch(r"\$\{[A-Z_][A-Z_0-9]*:-([^}]+)\}", value)
    return match.group(1) if match else value


def test_production_deployment_layout_is_minimal() -> None:
    assert (ROOT / "docker-compose.yml").is_file()
    assert sorted(p.name for p in ROOT.glob("docker-compose*.yml")) == [
        "docker-compose.i7-14700.example.yml",
        "docker-compose.lightweight.yml",
        "docker-compose.yml",
    ]
    assert sorted(p.name for p in ROOT.glob("deploy*.sh")) == [
        "deploy-full.sh",
        "deploy-lightweight.sh",
    ]
    assert (ROOT / "deploy-full.sh").is_file()
    assert (ROOT / "deploy-lightweight.sh").is_file()
    assert not (ROOT / "docker" / "docker-compose.yml").exists()
    assert not (ROOT / "scripts" / "install-optiplex.sh").exists()
    assert not (ROOT / "scripts" / "watchdog.sh").exists()
    assert not (ROOT / "scripts" / "backup.sh").exists()
    assert not (ROOT / "deploy").exists()


def test_deployment_scripts_have_valid_shell_syntax() -> None:
    for name in ("deploy-full.sh", "deploy-lightweight.sh"):
        result = subprocess.run(
            ["bash", "-n", str(ROOT / name)], check=False, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr


def test_release_workflow_builds_an_existing_dockerfile() -> None:
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    referenced = re.findall(r"^\s*file:\s*(\S+)\s*$", release, re.MULTILINE)
    assert referenced, "release workflow must build a container image"
    for dockerfile in referenced:
        assert (ROOT / dockerfile).is_file(), f"release references missing {dockerfile}"


def test_dockerfiles_run_as_non_root() -> None:
    dockerfiles = [
        ROOT / "Dockerfile",
        ROOT / "modules" / "llama" / "Dockerfile",
        ROOT / "modules" / "ollama" / "Dockerfile",
    ]
    for dockerfile in dockerfiles:
        directives = [
            line.strip()
            for line in dockerfile.read_text(encoding="utf-8").splitlines()
            if line.strip().upper().startswith("USER ")
        ]
        assert directives, f"{dockerfile.name} must declare USER for Trivy DS-0002"
        assert all("root" not in d.lower() for d in directives), directives


def test_gateway_image_has_no_pip_or_known_vulnerable_zlib() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "zlib1g" in dockerfile, "patched zlib1g must be installed at build time"
    assert "site-packages/pip" in dockerfile, "pip must be removed from the runtime image"
    assert "ensurepip" in dockerfile, "bundled pip wheel must not remain in the image"


def test_model_directory_can_point_at_host_home() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "MODEL_DIRECTORY=" not in env_example
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    volumes = compose["services"]["llama-small-server"]["volumes"]
    assert "${MODEL_DIRECTORY:?Set MODEL_DIRECTORY to an absolute host path}:/models:ro" in volumes
    for name in ("deploy-full.sh", "deploy-lightweight.sh"):
        script = (ROOT / name).read_text(encoding="utf-8")
        assert 'MODEL_DIRECTORY="${MODEL_DIRECTORY:-$HOME/models}"' in script
        assert '[[ "$MODEL_DIRECTORY" = /* ]]' in script


def test_example_provider_document_is_valid_and_opt_in() -> None:
    raw = yaml.safe_load((ROOT / "config" / "providers.example.yaml").read_text())
    document = parse_provider_document(raw, source="providers.example.yaml")

    assert document.providers["local"].required is True
    assert document.providers["embed"].required is False
    assert document.providers["embed"].base_url == "http://llama-embed-server:8080"
    assert document.providers["remote"].required is False
    assert document.providers["remote"].connect_timeout_seconds == 30
    assert document.models["remote-chat"].fallback == ("local-chat",)
    assert document.models["nomic-embed-text"].provider == "embed"
    assert document.default_embedding_model == "nomic-embed-text"
    assert document.aliases["embeddings"] == "nomic-embed-text"

    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "INFERENCE_PROVIDERS_CONFIG=" not in env_example
    assert "# INFERENCE_PROVIDERS_CONFIG=" not in env_example
    # Compose-level provider routing is verified in test_provider_compose_override_mounts_read_only_config.


def test_provider_config_is_mounted_read_only_in_both_deployments() -> None:
    for filename in ("docker-compose.yml", "docker-compose.lightweight.yml"):
        compose = yaml.safe_load((ROOT / filename).read_text())
        gateway = compose["services"]["jarvis-inference"]
        assert gateway["environment"]["INFERENCE_PROVIDERS_CONFIG"] == "/etc/jarvis/providers.yaml"
        assert any(mount.endswith(":/etc/jarvis/providers.yaml:ro") for mount in gateway["volumes"])
    assert (ROOT / "scripts" / "test_provider_container.sh").is_file()
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts/test_provider_container.sh" in ci


def test_benchmark_reports_concurrency_p95_and_reads_env_without_sourcing() -> None:
    script = (ROOT / "scripts" / "benchmark.sh").read_text(encoding="utf-8")
    harness = (ROOT / "scripts" / "benchmark.py").read_text(encoding="utf-8")

    # The shell entrypoint delegates benchmark behavior to Python; keep its
    # environment loader non-executable and verify the harness owns the metrics.
    assert 'exec python3 "$ROOT/scripts/benchmark.py"' in script
    assert 'source "$ROOT/.env"' not in script
    assert 'CONCURRENCY = max(1, int(os.getenv("CONCURRENCY", "1")))' in harness
    assert "ThreadPoolExecutor" in harness
    assert '"ttft_seconds": summarize(values("ttft_seconds"))' in harness
    assert '"aggregate_output_tokens_per_second"' in harness


def test_dedicated_nomic_embedding_engine_is_standard_in_both_profiles() -> None:
    for filename in ("docker-compose.yml", "docker-compose.lightweight.yml"):
        compose = yaml.safe_load((ROOT / filename).read_text())
        embed = compose["services"]["llama-embed-server"]
        assert embed["container_name"] == "jarvis-embed-server"
        assert embed["environment"]["LLAMA_ALIAS"] == "nomic-embed-text"
        assert "--embedding --pooling mean" in embed["environment"]["LLAMA_EXTRA_ARGS"]
        assert any(":8082:8080" in port for port in embed["ports"])


def test_provider_config_permissions_allow_container_app_user() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    production = (ROOT / "docs" / "PRODUCTION.md").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    script = (ROOT / "scripts" / "test_provider_container.sh").read_text(encoding="utf-8")

    assert "chmod 600 .env" in readme
    assert "chmod 644 config/providers.yaml" in readme
    assert "chmod 600 .env" in production
    assert "chmod 644 config/providers.yaml" in production
    assert "UID 10001" in production
    for name in ("deploy-full.sh", "deploy-lightweight.sh"):
        deployment = (ROOT / name).read_text(encoding="utf-8")
        assert "chmod 644 config/providers.yaml" in deployment
    assert "world-readable (0644) for this UID" in dockerfile
    assert "chmod 0644" in script
    assert "--user appuser" in script
    assert "test -r /etc/jarvis/providers.yaml" in script


def test_remote_gateway_configuration_is_documented() -> None:
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_text)
    llama = compose["services"]["llama-small-server"]
    gateway = compose["services"]["jarvis-inference"]

    assert "INFERENCE_BIND_ADDRESS=" not in env_example
    ports = [str(p) for p in gateway["ports"]]
    # Env-driven publish (`${INFERENCE_BIND_HOST:-0.0.0.0}:${INFERENCE_PORT:-8080}:8080`);
    # default keeps the documented remote-gateway posture (LAN peer VM -> 0.0.0.0:8080).
    assert any(p.startswith("${INFERENCE_BIND_HOST") for p in ports)
    assert (
        "${MODEL_DIRECTORY:?Set MODEL_DIRECTORY to an absolute host path}:/models:ro"
        in llama["volumes"]
    )
    assert "LLAMACPP_URL: http://llama-small-server:8080" in compose_text
    assert any(port.startswith("127.0.0.1:8085:8080") for port in llama["ports"])
    assert "LLAMACPP_THREADS=${SMALL_THREADS:-8}" in llama["environment"]
    assert "LLAMACPP_BATCH_THREADS=${SMALL_THREADS:-8}" in llama["environment"]
    assert _compose_default(llama["mem_limit"]) == "16g"
    ctx = next(e for e in llama["environment"] if e.startswith("LLAMA_CTX_SIZE=")).split("=", 1)[1]
    assert (
        _compose_default(ctx) == "32768"
    )  # small/newsroom role: 32k default (override via SMALL_CTX_SIZE)
    assert llama["pids_limit"] == 256
    assert llama["healthcheck"]["start_period"] == "120s"
    assert gateway["environment"]["MAX_LOADED_MODELS"] == "1"


def test_sd_server_publish_is_reachable_by_containers_and_vm_peers() -> None:
    """Loopback-only publish breaks same-host containers (host.docker.internal ->
    docker bridge gateway, not 127.0.0.1) and LAN inference-VM consumers."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    ports = [str(p) for p in compose["services"]["sd-server"]["ports"]]
    assert any(
        p.startswith("${SD_BIND_HOST:-0.0.0.0}:${SD_SERVER_PORT:-8095}:8080") for p in ports
    ), ports
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "# SD_BIND_HOST=" in env_example


def test_two_chat_engine_topology_small_plus_coding() -> None:
    """Two default chat engines (always-on gemma3-4b automation/Newsroom +
    profile-gated Qwen3-8B coding/review moe) plus optional profile-gated
    engines (coder/qwen4/ik) that never replace the defaults. Older engines
    stay supported: routes select the engine, consumers keep role names."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert "llama-server" not in services
    assert "llama-coding-server" not in services

    small = services["llama-small-server"]
    assert small["container_name"] == "jarvis-llama-small-server"
    assert "profiles" not in small or not small.get("profiles")
    assert any(port.startswith("127.0.0.1:8085:8080") for port in small["ports"])
    assert "LLAMA_ALIAS=gemma3-4b" in small["environment"]
    assert "LLAMA_MODEL=/models/gemma3-4b/gemma-3-4b-it-Q4_K_M.gguf" in small["environment"]
    assert "LLAMACPP_REASONING=off" in small["environment"]
    assert _compose_default(small["mem_limit"]) == "16g"

    moe = services["llama-moe-server"]
    assert moe["profiles"] == ["moe"]
    # Both engines keep reasoning off: adaptive thinking was measured to
    # burn the whole output budget with empty final content (even budgeted
    # at 1024 tokens it overthinks trivial coding prompts); deliberation
    # discipline lives in client harnesses (instructions/compaction).
    assert "LLAMACPP_REASONING=off" in moe["environment"]
    assert "LLAMACPP_REASONING_FORMAT=none" in moe["environment"]
    # 512MiB prompt cache: the old 4096MiB + 4x32k KV pool demanded ~18GiB
    # against the 12g limit and thrashed the cgroup (deep audit, Dec 2026).
    assert "LLAMACPP_CACHE_RAM_MIB=512" in moe["environment"]
    assert _compose_default(moe["mem_limit"]) == "12g"
    # Qwen3-8B Q4 (~5GB) with 2x16k unified-KV slots for coding/review.
    moe_ctx = next(e for e in moe["environment"] if e.startswith("LLAMA_CTX_SIZE=")).split("=", 1)[
        1
    ]
    assert _compose_default(moe_ctx) == "16384"
    assert "LLAMACPP_PARALLEL=2" in moe["environment"]
    # Unified KV pool: slots share the total KV budget dynamically.
    assert "LLAMACPP_KV_UNIFIED=true" in moe["environment"]
    assert not any("LLAMACPP_SPEC_TYPE" in e for e in moe["environment"])
    assert not any("LLAMACPP_SPEC_TYPE" in e for e in small["environment"])
    small_parallel = next(
        e for e in small["environment"] if e.startswith("LLAMACPP_PARALLEL=")
    ).split("=", 1)[1]
    small_cache = next(
        e for e in small["environment"] if e.startswith("LLAMACPP_CACHE_RAM_MIB=")
    ).split("=", 1)[1]
    assert _compose_default(small_parallel) == "2"
    assert _compose_default(small_cache) == "1024"  # prompt-cache sized to 2.3GiB weights
    assert "LLAMACPP_REASONING=off" in small["environment"]
    assert "qwen3-8b" in str(moe["environment"])
    assert "mellum-2.1-thinking" not in str(moe["environment"])

    # config/providers.yaml is gitignored deployment config (host-mounted);
    # the tracked example carries the same topology for fresh checkouts.
    providers = yaml.safe_load(
        (ROOT / "config" / "providers.example.yaml").read_text(encoding="utf-8")
    )
    assert providers["providers"]["local"]["base_url"] == "http://llama-small-server:8080"
    assert providers["models"]["local-chat"]["upstream_model"] == "gemma3-4b"
    # Gateway-owned role vocabulary: consumers reference roles, not engines.
    assert set(providers["aliases"]) >= {"default", "automation", "coding", "embeddings", "image"}
    for target in providers["aliases"].values():
        assert target in providers["models"]

    # Dedicated finance engine for the full deployment; no Gemma fallback.
    finance = services["llama-finance-server"]
    assert "profiles" not in finance or not finance.get("profiles")
    assert finance["container_name"] == "jarvis-llama-finance-server"
    assert any(port.startswith("127.0.0.1:8089:8080") for port in finance["ports"])
    assert "LLAMA_ALIAS=qwen3.5-4b" in finance["environment"]
    assert (
        "LLAMA_MODEL=${FINANCE_MODEL:-/models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf}"
        in finance["environment"]
    )
    assert "LLAMACPP_REASONING=off" in finance["environment"]
    assert "LLAMACPP_REASONING_FORMAT=none" in finance["environment"]
    assert "LLAMACPP_PARALLEL=1" in finance["environment"]
    assert _compose_default(finance["mem_limit"]) == "8g"
    assert providers["providers"]["finance"]["required"] is False
    assert providers["providers"]["finance"]["base_url"] == "http://llama-finance-server:8080"
    assert providers["models"]["qwen3.5-4b"]["provider"] == "finance"
    assert providers["models"]["qwen3.5-4b"]["upstream_model"] == "qwen3.5-4b"
    assert "fallback" not in providers["models"]["qwen3.5-4b"]
    assert providers["aliases"]["finance"] == "qwen3.5-4b"
    # Heavy coder/ik routes are disabled on CPU-only hosts; coding uses the small model.
    assert providers["providers"]["coder"]["required"] is False
    assert providers["providers"]["ik"]["type"] == "ik_llamacpp"
    assert "qwen3-coder-30b-a3b" not in providers["models"]
    assert "qwen3-coder-30b-a3b-ik" not in providers["models"]
    assert providers["aliases"]["coding"] == "local-chat"
    assert providers["aliases"]["big_coding"] == "local-chat"
    assert providers["model_roles"]["coding"] == "local-chat"
    assert services["llama-coder-server"]["profiles"] == ["coder"]
    assert services["llama-qwen4-server"]["profiles"] == ["qwen4"]
    assert services["llama-ik-server"]["profiles"] == ["ik"]
    deploy_full = (ROOT / "deploy-full.sh").read_text(encoding="utf-8")
    assert "llama-finance-server" in deploy_full

    # Every active provider must carry explicit request/connect timeouts.
    for provider_name, provider in providers["providers"].items():
        assert provider.get("timeout_seconds", 0) > 0, provider_name
        assert provider.get("connect_timeout_seconds", 0) > 0, provider_name

    lightweight = yaml.safe_load(
        (ROOT / "config" / "providers.lightweight.yaml").read_text(encoding="utf-8")
    )
    assert "coder" not in lightweight["providers"]
    assert lightweight["aliases"]["coding"] == "gemma3-4b"
    for provider_name, provider in lightweight["providers"].items():
        assert provider.get("timeout_seconds", 0) > 0, provider_name
        assert provider.get("connect_timeout_seconds", 0) > 0, provider_name

    dockerfile = (ROOT / "modules" / "llama" / "Dockerfile").read_text(encoding="utf-8")
    # b13146+ is required for Qwen4 GGUFs (qwen4 tokenizer); b12671 fails load.
    # b13171 is the latest continuous build at bump time (Dec 2026).
    assert "ARG LLAMA_CPP_RELEASE=b13171" in dockerfile


def test_ocr_and_sdxl_are_in_both_canonical_deployments() -> None:
    for filename in ("docker-compose.yml", "docker-compose.lightweight.yml"):
        compose = yaml.safe_load((ROOT / filename).read_text(encoding="utf-8"))
        services = compose["services"]
        assert "ocr-server" in services
        assert "sd-server" in services
        assert _compose_default(services["ocr-server"]["mem_limit"]) == "384m"
        assert services["ocr-server"]["read_only"] is True
        assert services["sd-server"]["profiles"] == ["image-generation"]
    app = (ROOT / "modules" / "ocr-server" / "app.py").read_text(encoding="utf-8")
    assert '@app.post("/ocr")' in app
    assert "MAX_UPLOAD" in app
    assert "compare_digest" in app
    assert "tesseract-ocr-ben" in (ROOT / "modules" / "ocr-server" / "Dockerfile").read_text(
        encoding="utf-8"
    )


def test_gateway_compose_env_vars_are_actually_read_by_code() -> None:
    """Documented deployment knobs must be parsed, not silently ignored.

    inference/config.py is the single source of truth: env entries that the
    code never reads were removed from compose, and this guard keeps them out.
    """
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    env_keys = set(compose["services"]["jarvis-inference"].get("environment") or {})
    sources = "\n".join(path.read_text() for path in (ROOT / "inference").rglob("*.py"))
    ignored = []
    for key in sorted(env_keys):
        pattern = (
            rf"(?:getenv|_env_[a-z_]+|_optional_float|_optional_int|_optional_path|environ\.get|environ\[)"
            rf"\(\s*[\"']{re.escape(key)}[\"']"
        )
        if not re.search(pattern, sources, re.S):
            ignored.append(key)
    assert ignored == [], f"compose sets env vars the gateway ignores: {ignored}"
