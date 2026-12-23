"""Regression tests for the optional whisper.cpp engine module."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _module():
    path = Path(__file__).resolve().parents[1] / "modules" / "whisper-server" / "server.py"
    spec = importlib.util.spec_from_file_location("lumora_whisper_engine", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_upload_and_converted_paths_are_distinct(tmp_path: Path) -> None:
    module = _module()
    source, converted = module._work_paths(tmp_path, "clip.wav")
    assert source != converted
    assert source.suffix == ".wav"
    assert converted.name == "converted.wav"


def test_segments_are_parsed_from_whisper_json() -> None:
    module = _module()
    segments = module._parse_segments(
        {
            "transcription": [
                {"offsets": {"from": 0, "to": 1500}, "text": " hello"},
                {"offsets": {"from": 1500, "to": 2400}, "text": " world"},
            ]
        }
    )
    assert [segment["text"] for segment in segments] == ["hello", "world"]
    assert segments[1]["start"] == 1.5
