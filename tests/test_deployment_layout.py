import re
import subprocess
from pathlib import Path

import yaml

from inference.provider_config import parse_provider_document

ROOT = Path(__file__).resolve().parents[1]


def test_production_deployment_layout_is_minimal() -> None:
    assert (ROOT / "docker-compose.yml").is_file()
    compose_files = {path.name for path in ROOT.glob("docker-compose*.yml")}
    assert compose_files == {"docker-compose.yml", "docker-compose.lightweight.yml"}
    assert (ROOT / "deploy-lightweight.sh").is_file()
    assert (ROOT / "deploy-full.sh").is_file()
    assert not (ROOT / "scripts" / "install.sh").exists()
    assert not (ROOT / "deploy.sh").exists()
    assert not (ROOT / "docker" / "docker-compose.yml").exists()
    assert not (ROOT / "scripts" / "install-optiplex.sh").exists()
    assert not (ROOT / "scripts" / "watchdog.sh").exists()
    assert not (ROOT / "scripts" / "backup.sh").exists()
    assert not (ROOT / "deploy").exists()


def test_deployment_scripts_have_valid_shell_syntax() -> None:
    for script in ("deploy-lightweight.sh", "deploy-full.sh"):
        result = subprocess.run(
            ["bash", "-n", str(ROOT / script)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{script}: {result.stderr}"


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
    assert any("MODEL_DIRECTORY" in mount and mount.endswith(":/models:ro") for mount in volumes)
    installer = (ROOT / "deploy-full.sh").read_text(encoding="utf-8")
    assert 'MODEL_DIRECTORY="${MODEL_DIRECTORY:-$HOME/models}"' in installer
    assert "must be an absolute path" in installer


def test_example_provider_document_is_valid_and_opt_in() -> None:
    raw = yaml.safe_load((ROOT / "config" / "providers.example.yaml").read_text())
    document = parse_provider_document(raw, source="providers.example.yaml")

    assert document.providers["local"].required is True
    assert document.providers["remote"].required is False
    assert document.providers["remote"].connect_timeout_seconds == 30
    assert document.models["remote-chat"].fallback == ("local-chat",)
    assert document.default_embedding_model == "nomic-embed-text"
    assert "embed" in document.providers

    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "INFERENCE_PROVIDERS_CONFIG=" not in env_example
    assert "# INFERENCE_PROVIDERS_CONFIG=" not in env_example
    # Compose-level provider routing is verified in test_provider_compose_override_mounts_read_only_config.


def test_provider_compose_override_mounts_read_only_config() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    gateway = compose["services"]["jarvis-inference"]

    assert gateway["environment"]["INFERENCE_PROVIDERS_CONFIG"] == ("/etc/jarvis/providers.yaml")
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


def test_default_provider_config_and_compose_include_dedicated_embeddings() -> None:
    raw = yaml.safe_load((ROOT / "config" / "providers.example.yaml").read_text())
    document = parse_provider_document(raw, source="providers.example.yaml")

    assert document.providers["local"].required is True
    assert document.providers["embed"].required is False
    assert document.models["nomic-embed-text"].capabilities == ("embeddings",)
    assert document.default_embedding_model == "nomic-embed-text"

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    embed = compose["services"]["llama-embed-server"]
    assert embed["container_name"] == "jarvis-embed-server"
    assert embed["environment"]["LLAMA_ALIAS"] == "nomic-embed-text"
    assert "--embedding --pooling mean" in embed["environment"]["LLAMA_EXTRA_ARGS"]
    assert any(":8082:8080" in port for port in embed["ports"])
    gateway = compose["services"]["jarvis-inference"]
    assert gateway["environment"]["INFERENCE_PROVIDERS_CONFIG"] == "/etc/jarvis/providers.yaml"
    assert gateway["depends_on"]["llama-embed-server"]["condition"] == "service_healthy"
    assert any(mount.endswith(":/etc/jarvis/providers.yaml:ro") for mount in gateway["volumes"])


def test_provider_config_permissions_allow_container_app_user() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    production = (ROOT / "docs" / "PRODUCTION.md").read_text(encoding="utf-8")
    compose = (ROOT / "deploy-full.sh").read_text(encoding="utf-8")
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    script = (ROOT / "scripts" / "test_provider_container.sh").read_text(encoding="utf-8")

    assert "chmod 600 .env" in readme
    assert "chmod 644 config/providers.yaml" in readme
    assert "chmod 600 .env" in production
    assert "chmod 644 config/providers.yaml" in production
    assert "UID 10001" in production
    assert "chmod 644 config/providers.yaml" in compose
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
    assert any(
        "MODEL_DIRECTORY" in mount and mount.endswith(":/models:ro") for mount in llama["volumes"]
    )
    assert "LLAMACPP_URL: http://llama-small-server:8080" in compose_text
    assert any(port.startswith("127.0.0.1:8085:8080") for port in llama["ports"])
    assert "LLAMACPP_THREADS=8" in llama["environment"]
    assert "LLAMACPP_BATCH_THREADS=8" in llama["environment"]
    assert llama["mem_limit"] == "16g"
    assert "LLAMA_CTX_SIZE=131072" in llama["environment"]  # Gemma 3: 128K context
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
    """Exactly two chat engines: always-on gemma3-4b (automation/Newsroom)
    and profile-gated Qwen3-Coder-30B coding (moe). The former 9B default engine
    and the evaluated Qwen4 coding candidate are not deployed services."""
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
    assert small["mem_limit"] == "16g"

    moe = services["llama-moe-server"]
    assert moe["profiles"] == ["moe"]
    # Both engines keep reasoning off: adaptive thinking was measured to
    # burn the whole output budget with empty final content (even budgeted
    # at 1024 tokens it overthinks trivial coding prompts); deliberation
    # discipline lives in client harnesses (instructions/compaction).
    assert "LLAMACPP_REASONING=off" in moe["environment"]
    assert "LLAMACPP_REASONING_FORMAT=none" in moe["environment"]
    assert "LLAMACPP_CACHE_RAM_MIB=8192" in moe["environment"]
    assert moe["mem_limit"] == "48g"
    # Per-slot context with parallel=4: entrypoint passes
    # --ctx-size = CTX_SIZE x PARALLEL, so 65536 x 4 keeps total KV at the
    # previous single-slot budget (262144 tokens) while giving coding
    # subagents 4 parallel slots. 262144 x 4 (~1M KV tokens) OOMs the 48g
    # limit at load. Speculative decoding is off for both engines
    # (ngram-cache forces single-slot in the entrypoint).
    assert "LLAMA_CTX_SIZE=65536" in moe["environment"]
    assert "LLAMACPP_PARALLEL=4" in moe["environment"]
    # Unified KV pool: main thread can use the full 262144 pool when
    # subagent slots are idle (same total KV budget, shared dynamically).
    assert "LLAMACPP_KV_UNIFIED=true" in moe["environment"]
    assert not any("LLAMACPP_SPEC_TYPE" in e for e in moe["environment"])
    assert not any("LLAMACPP_SPEC_TYPE" in e for e in small["environment"])
    assert "LLAMACPP_PARALLEL=2" in small["environment"]
    assert "LLAMACPP_CACHE_RAM_MIB=8192" in small["environment"]
    assert "LLAMACPP_REASONING=off" in small["environment"]
    assert "mellum-2.1-thinking" in str(moe["environment"])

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

    dockerfile = (ROOT / "modules" / "llama" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM ghcr.io/ggml-org/llama.cpp:server" in dockerfile
    assert "COPY --chmod=0755 entrypoint.sh /opt/jarvis/entrypoint.sh" in dockerfile
    assert "USER 10001:10001" in dockerfile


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


def test_lightweight_compose_is_sized_for_two_vcpu_eight_gib() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.lightweight.yml").read_text())
    services = compose["services"]
    chat = services["llama-small-server"]
    embeddings = services["llama-embed-server"]
    gateway = services["jarvis-inference"]

    assert chat["cpus"] == 1.25
    assert chat["mem_limit"] == "5500m"
    assert "LLAMA_CTX_SIZE=8192" in chat["environment"]
    assert "LLAMACPP_PARALLEL=1" in chat["environment"]
    assert embeddings["cpus"] == 0.25
    assert embeddings["mem_limit"] == "768m"
    assert gateway["cpus"] == 0.5
    assert gateway["mem_limit"] == "512m"
    assert gateway["environment"]["MAX_CONTEXT_LENGTH"] == "8192"
    assert "LLAMA_EXTRA_ARGS=--embedding --pooling mean" not in chat["environment"]


def test_engine_services_use_akrbyte_published_images_without_source_mounts() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    llama = services["llama-small-server"]
    sd = services["sd-server"]

    assert "ghcr.io/akr-byte/jarvis-llama:main" in llama["image"]
    assert "modules/llama/entrypoint.sh" not in str(llama.get("volumes", []))
    assert "ghcr.io/akr-byte/jarvis-sd:main" in sd["image"]
    assert "build" not in sd


def test_both_deployments_include_dedicated_embeddings_and_optional_sd() -> None:
    for filename in ("docker-compose.yml", "docker-compose.lightweight.yml"):
        compose = yaml.safe_load((ROOT / filename).read_text())
        services = compose["services"]
        assert "llama-embed-server" in services
        assert (
            services["jarvis-inference"]["depends_on"]["llama-embed-server"]["condition"]
            == "service_healthy"
        )
        assert services["sd-server"]["profiles"] == ["image-generation"]
        assert any(
            "MODEL_DIRECTORY" in mount for mount in services["llama-embed-server"]["volumes"]
        )


def test_docker_build_context_excludes_model_weights_and_unused_compose_volume() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text()
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())

    assert "models/" in dockerignore
    assert "**/*.gguf" in dockerignore
    assert "wan-hf" not in compose.get("volumes", {})
