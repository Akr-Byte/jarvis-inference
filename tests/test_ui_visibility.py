"""Static contract for the UI visibility additions (tasks page, capabilities,
audio status, benchmarks, usage budget, and conditional runs polling)."""

from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "inference" / "static" / "ui.html"


def _html() -> str:
    return UI.read_text(encoding="utf-8")


def test_task_page_and_controls_present():
    html = _html()
    for element_id in (
        "taskKind",
        "taskModel",
        "taskInput",
        "taskSubmitBtn",
        "taskSubmitMeta",
        "taskJobs",
        "benchmarks",
        "usageBudget",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert 'data-page="tasks"' in html
    assert 'href="#/tasks"' in html
    assert "submitTask()" in html
    assert "cancelTask(" in html
    assert "async function submitTask" in html
    assert "async function cancelTask" in html


def test_dashboard_shows_capabilities_and_audio_status():
    html = _html()
    assert 'id="capabilities"' in html
    assert 'id="audioStatus"' in html
    assert "function renderCapabilities" in html
    assert "function renderAudioStatus" in html
    assert "JSON.stringify(v)" in html  # workloads/model_roles can be objects


def test_refresh_fetches_new_endpoints_and_conditional_runs():
    html = _html()
    for endpoint in (
        "/v1/capabilities",
        "/v1/inference/audio-status",
        "/v1/benchmarks",
        "/v1/usage/budget",
        "/v1/tasks/",
    ):
        assert endpoint in html, endpoint
    assert "if (currentPage() === 'runs')" in html
    assert "paths.push(runsPath)" in html


def test_setHtmlIfChanged_and_hidden_tab_pause_preserved():
    html = _html()
    assert "function setHtmlIfChanged" in html
    assert "document.hidden" in html


def test_task_kind_options_cover_all_task_kinds():
    html = _html()
    for kind in (
        "chat",
        "embedding",
        "vision",
        "image_generation",
        "image_editing",
        "video_generation",
        "image_to_video",
        "text_to_video",
        "audio_speech",
        "audio_transcription",
        "ocr",
        "reranking",
        "batch",
    ):
        assert f'<option value="{kind}">' in html, kind


def test_task_job_error_rendering_handles_dict_error():
    html = _html()
    assert "JSON.stringify(j.error)" in html


def test_cancel_task_uses_delete_on_task_endpoint():
    html = _html()
    assert "'DELETE'" in html
    assert "/v1/tasks/' + encodeURIComponent(id)" in html or "encodeURIComponent(j.id)" in html


def test_task_polling_uses_job_id_not_object():
    html = _html()
    assert "for (const j of _taskJobs)" in html
    assert "encodeURIComponent(j.id)" in html


def test_model_catalog_has_load_unload_actions():
    html = _html()
    assert "modelAction(" in html
    assert "/v1/models/' + encodeURIComponent(id) + '/'" in html


def test_refresh_defines_poll_inflight_guard():
    html = _html()
    assert "let _pollInFlight = false;" in html
    assert "if (_pollInFlight) return;" in html
