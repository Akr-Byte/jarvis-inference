"""Static contract for the Image Playground in the gateway UI (ui.html)."""

from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "inference" / "static" / "ui.html"


def _html() -> str:
    return UI.read_text(encoding="utf-8")


def test_image_playground_controls_present():
    html = _html()
    for element_id in (
        "imgPrompt",
        "imgNegative",
        "imgStyle",
        "imgWidth",
        "imgHeight",
        "imgSteps",
        "imgCfg",
        "imgSeed",
        "imgGenBtn",
        "imgStopBtn",
        "imgDownloadBtn",
        "imgResult",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert "runImageGeneration()" in html
    assert "stopImageGeneration()" in html


def test_image_playground_uses_gateway_txt2img_proxy():
    html = _html()
    # Same-origin proxy route (auth + run recording live in
    # inference/api/images.py), never a direct sd-server call.
    assert "fetch('/sdapi/v1/txt2img'" in html
    assert "sdapi/v1/txt2img" in html


def test_animated_style_is_default_preset():
    html = _html()
    assert '<option value="animated" selected>' in html
    assert "Animated editorial illustration (cartoonized)" in html
    # Positive framing travels with every preset (face exclusions live
    # only in the negative prompt; naming faces in the positive prompt
    # primes the model to draw them).
    assert "backs and shoulders toward camera" in html
    assert "no visible faces, no close-up faces" not in html
    assert "Animated / cartoonized (default)" in html


def test_dashboard_pages_and_system_stats_present():
    html = _html()
    for page in ("dashboard", "runs", "models", "images", "playground", "system", "tasks"):
        assert f'data-page="{page}"' in html, page
        assert f'href="#/{page}"' in html, page
    for element_id in (
        "pageNav",
        "sysStrip",
        "sysTiles",
        "sysContext",
        "modelCatalog",
        "runsPrev",
        "runsNext",
        "runsPageInfo",
        "runDetail",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert "/v1/inference/system-stats" in html
    assert "renderSystem" in html
    assert "showRunDetail" in html
