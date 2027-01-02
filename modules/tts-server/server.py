"""Local CPU speech-synthesis engine used by jarvis-inference.

Exposes an OpenAI-compatible ``POST /v1/audio/speech`` returning audio bytes.
Engines, in priority order: Piper (if a model is configured), espeak-ng/espeak.
This service owns no workflow state; it is a thin, replaceable model host.
"""

from __future__ import annotations

import hmac
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

API_KEY = os.getenv("TTS_SERVER_API_KEY", "").strip()
PIPER_BIN = os.getenv("PIPER_BIN", "piper")
PIPER_MODEL_PATH = os.getenv("PIPER_MODEL_PATH", "").strip()
ESPEAK_BIN = shutil.which("espeak-ng") or shutil.which("espeak") or ""
DEFAULT_VOICE = os.getenv("TTS_VOICE", "en").strip() or "en"
BASE_WPM = 165
FFMPEG_BIN = os.getenv("FFMPEG_BIN", "ffmpeg")

app = FastAPI(title="Lumora TTS engine", version="0.1.0")

_ESPEAK_VOICE = re.compile(r"^[a-z]{2,3}(?:[-+][A-Za-z0-9]+)?$")


class SpeechRequest(BaseModel):
    model: str = "speech"
    input: str = Field(min_length=1, max_length=20000)
    voice: str | None = None
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


def _check_auth(authorization: str | None) -> None:
    if not API_KEY:
        return
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not hmac.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="invalid API key")


def _piper_ready() -> bool:
    return (
        bool(PIPER_MODEL_PATH)
        and Path(PIPER_MODEL_PATH).is_file()
        and bool(shutil.which(PIPER_BIN))
    )


def _engine() -> str:
    if _piper_ready():
        return "piper"
    if ESPEAK_BIN:
        return "espeak"
    return "unavailable"


@app.get("/health")
def health() -> dict[str, object]:
    engine = _engine()
    return {
        "status": "ok" if engine != "unavailable" else "degraded",
        "engine": engine,
        "model": Path(PIPER_MODEL_PATH).name if _piper_ready() else None,
        "espeak": bool(ESPEAK_BIN),
        "piper": _piper_ready(),
    }


def _espeak_voice(requested: str | None) -> str:
    if requested and _ESPEAK_VOICE.fullmatch(requested):
        return requested
    return DEFAULT_VOICE


def _synthesize_wav(text: str, voice: str | None, speed: float, workdir: Path) -> Path:
    output = workdir / "speech.wav"
    if _piper_ready():
        command = [
            PIPER_BIN,
            "--model",
            PIPER_MODEL_PATH,
            "--output_file",
            str(output),
            "--length_scale",
            f"{1.0 / max(0.25, speed):.3f}",
        ]
        try:
            result = subprocess.run(
                command, input=text, capture_output=True, text=True, timeout=300
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="piper synthesis timed out") from exc
        if result.returncode == 0 and output.is_file():
            return output
    if ESPEAK_BIN:
        text_file = workdir / "speech.txt"
        text_file.write_text(text, encoding="utf-8")
        try:
            result = subprocess.run(
                [
                    ESPEAK_BIN,
                    "-v",
                    _espeak_voice(voice),
                    "-s",
                    str(int(BASE_WPM * speed)),
                    "-w",
                    str(output),
                    "-f",
                    str(text_file),
                ],
                capture_output=True,
                text=True,
                timeout=300,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="espeak synthesis timed out") from exc
        if result.returncode == 0 and output.is_file():
            return output
        raise HTTPException(status_code=502, detail=f"espeak failed: {result.stderr.strip()[:300]}")
    raise HTTPException(
        status_code=503,
        detail="No speech engine installed (install espeak-ng or configure Piper)",
    )


def _convert(source: Path, response_format: str, workdir: Path) -> tuple[bytes, str]:
    if response_format == "wav":
        return source.read_bytes(), "audio/wav"
    codecs = {
        "mp3": ("audio/mpeg", ["-codec:a", "libmp3lame", "-qscale:a", "4", "out.mp3"]),
        "opus": ("audio/ogg", ["-codec:a", "libopus", "-b:a", "48k", "out.opus"]),
        "aac": ("audio/aac", ["-codec:a", "aac", "-b:a", "128k", "out.m4a"]),
        "flac": ("audio/flac", ["-codec:a", "flac", "out.flac"]),
    }
    if response_format not in codecs:
        raise HTTPException(
            status_code=400, detail=f"unsupported response_format {response_format!r}"
        )
    if not shutil.which(FFMPEG_BIN):
        raise HTTPException(
            status_code=400,
            detail=f"response_format {response_format!r} requires ffmpeg; request wav instead",
        )
    media_type, args = codecs[response_format]
    command = [FFMPEG_BIN, "-y", "-loglevel", "error", "-i", str(source), *args]
    try:
        result = subprocess.run(command, cwd=workdir, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail="audio conversion timed out") from exc
    if result.returncode != 0:
        raise HTTPException(
            status_code=502, detail=f"audio conversion failed: {result.stderr[:300]}"
        )
    return (workdir / args[-1]).read_bytes(), media_type


@app.post("/v1/audio/speech")
def speech(payload: SpeechRequest, authorization: str | None = Header(default=None)) -> Response:
    _check_auth(authorization)
    text = payload.input.strip()
    if not text:
        raise HTTPException(status_code=400, detail="input is required")
    with tempfile.TemporaryDirectory(prefix="lumora-tts-") as raw_dir:
        workdir = Path(raw_dir)
        wav = _synthesize_wav(text, payload.voice, payload.speed, workdir)
        body, media_type = _convert(wav, payload.response_format, workdir)
    return Response(content=body, media_type=media_type)
