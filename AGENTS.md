# AI Agent Repository Instructions

## Release and dependency rule
- Consume `jarvis-agent-core` from a published PyPI release in merge-ready changes. Update exact pins in `pyproject.toml`, `requirements.txt`, Docker/CI assertions, docs, and tests together.
- Keep OpenAI-compatible `/v1` behavior, request/correlation ID propagation, and error envelope compatibility intact.

## Local pre-commit/pre-push gate (required)
Before any commit or push, run local checks and do not push if they fail:
- `python -m ruff check .`
- `python -m ruff format --check .`
- `python -m pytest -q` (or targeted tests plus CI-critical suites when full suite is expensive; document what ran)
- `python scripts/check_release_consistency.py` if present

Run CI-parity checks for touched areas (Docker/config/scripts) before pushing. CI must be expected green before push.
