# AI Agent Repository Instructions

## Branch and MR workflow for AI agents

Before starting any new audit, feature, or bug-fix task, check that all open merge requests/pull requests in this repository are merged or explicitly blocked by the user. If none are open, create a fresh branch from the repository's default branch (`main`, or `master` for Forge) with a descriptive name matching the work, such as `audit/feature-gap-review`, `fix/release-ruff`, or `docs/ai-agent-branch-workflow`.

Never push follow-up work to an already-merged feature branch; that hides changes from review and MR visibility. For cross-repository work, use the same descriptive branch name in each affected repository where possible, open a separate MR/PR for every repository, and include the audit scope plus verification evidence in each description.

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

## Before committing / pushing (always; local CI parity)
You MUST NOT commit or push unless **all local checks pass**. Run the same checks
CI runs, **locally, first**; do not commit/push with anything red. Re-run after
resolving merge conflicts.

- **Unit tests:** `python -m pytest -q` (or `npm test` + `npm run build` for UI;
  repo-specific equivalent). **No failing tests.** Never skip/disable/faking tests
  to make CI green; if a test looks wrong, fix it openly and say why. Record what ran.
- **Formatting:** `ruff format --check .` (or `src tests`; `npm run format:check`
  for UI). Apply `ruff format`; no unformatted code.
- **Lint:** `ruff check .` (repo scope; minimum `--select E9,F63,F7,F82`).
- **Type checks** where applicable: `mypy src`. **Build** when packaging touched.
- **Compose:** `docker compose config` when compose/runtime files change.
- **CI parity:** inspect `.github/workflows/`; run the same commands locally.
  **CI must be expected green once committed.** Run `check_release_consistency`,
  `mypy`, coverage thresholds, image/conformance checks as CI requires. If a CI
  check cannot be run locally, say so explicitly; do not assume it passes.
- Keep docs, changelog, version, tests consistent. Commit only green; push only green.
