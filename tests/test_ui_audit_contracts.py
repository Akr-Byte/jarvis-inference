"""Static regression contracts for the dashboard UI audit fixes."""

from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "inference" / "static" / "ui.html"


def _html() -> str:
    return UI.read_text(encoding="utf-8")


def test_request_mix_uses_object_counts():
    html = _html()
    assert "const kindEntries = Object.entries(byKind).map" in html
    assert "v.runs" in html
    assert "['Kind','Runs','Total tokens']" in html


def test_runtime_tiles_match_status_payload():
    html = _html()
    assert "statusBody.engine_runtime" in html
    assert "engine.state" in html
    assert "engine.model_id" in html
    assert "engine.server_context_capacity" in html
    assert "runtime.concurrency ?? runtime.max_concurrent_requests" in html
    assert "resources.admission_memory_available_gb" in html
    assert "renderCards(status ? status.runtime : null, stats)" in html


def test_model_roles_handles_workloads_and_string_roles():
    html = _html()
    assert "modelRoles.workloads || modelRoles.workload_defaults" in html
    assert "typeof v === 'string' ? v" in html
    assert "modelRoles.policies" in html


def test_auth_and_permission_handling_are_explicit():
    html = _html()
    assert 'id="permissionBanner"' in html
    assert "const ADMIN_PATHS = new Set" in html
    assert "_operatorBlocked = true" in html
    assert "_budgetBlocked = true" in html
    assert "resetDashboardForAuth" in html
    assert "function api(path, opts={})" in html
    assert "new AbortController()" in html
    assert "request timed out" in html
    assert "if (e.status === 401) refresh();" in html


def test_panel_errors_clear_and_notice_403():
    html = _html()
    assert "function showPanelNotice" in html
    assert "panelStatus" in html
    assert "showPanelError(id, '')" in html
    assert "showPanelNotice(id, '')" in html
    assert "Running tasks require an admin credential." in html
    assert "Provider health requires an admin credential." in html
    assert "System resources require an admin credential." in html


def test_task_polling_updates_results_usage_and_handles_terminal_errors():
    html = _html()
    assert "j.result = job.result" in html
    assert "j.usage = job.usage" in html
    assert "TASK_NOT_FOUND" in html
    assert "TASK_UNAVAILABLE" in html
    assert (
        "if (j.status === 'succeeded' || j.status === 'failed' || j.status === 'cancelled') continue;"
        in html
    )


def test_task_templates_cover_kinds_and_truncate_results():
    html = _html()
    assert "const TASK_TEMPLATES = {" in html
    for kind in (
        "chat:",
        "embedding:",
        "ocr:",
        "vision:",
        "image_generation:",
        "image_editing:",
        "audio_speech:",
        "audio_transcription:",
        "reranking:",
        "video_generation:",
        "image_to_video:",
        "text_to_video:",
        "batch:",
    ):
        assert kind in html, kind
    assert "function loadTaskTemplate()" in html
    assert "resultFull.length > 500" in html


def test_runs_filter_is_client_side_and_paginated():
    html = _html()
    assert "'/runs?limit=' + _runsLimit + '&offset=' + _runsOffset" in html
    assert "&model=' + encodeURIComponent(modelFilter)" not in html
    assert "Model and status filters apply to the runs loaded on this page." in html
    assert "hasFilter ? 'No runs match the filters on this page.'" in html


def test_image_playground_validation_and_abort_restore():
    html = _html()
    assert "seed must be an integer >= -1" in html
    assert "width/height must be integers between 256 and 2048" in html
    assert "previousChildren" in html
    assert "result.replaceChildren(...Array.from(previousChildren" in html
    assert "Download PNG" in html
    assert "jarvis-image-' + new Date().toISOString()" in html


def test_copy_fallback_and_run_detail_actions():
    html = _html()
    assert "async function copyText(text)" in html
    assert "document.execCommand('copy')" in html
    assert "Copy JSON" in html
    assert "async function downloadRunDetail()" in html
    assert "await copyText(text)" in html


def test_providers_and_models_show_current_fields():
    html = _html()
    assert "health_checked_seconds_ago" in html
    assert "badge unknown" in html
    assert "m.alias_of" in html
    assert "m.context_length ?? m.max_model_len" in html
    assert "JSON.stringify(m.sampling || {})" in html


def test_routing_runs_setup_on_navigation_and_usage_is_explained():
    html = _html()
    assert "window.addEventListener('hashchange', () => {" in html
    assert "A tenant-scoped API key is required to view the tenant USD budget." in html
    assert "No tenant budget context for this credential." in html
    assert 'rel="icon"' in html
