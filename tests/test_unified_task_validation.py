from __future__ import annotations

import pytest
from fastapi import HTTPException

from inference.api import tasks


@pytest.mark.parametrize(
    "url",
    ["http://callback.example/hook", "https://user:pass@callback.example/hook"],
)
def test_callback_url_validation_rejects_unsafe_urls(url: str) -> None:
    with pytest.raises(HTTPException, match="HTTPS URL"):
        tasks._validate_callback_url(url)


def test_callback_url_validation_allows_https_without_credentials() -> None:
    tasks._validate_callback_url("https://callback.example/hook")
