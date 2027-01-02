"""whisper.cpp speech-to-text engine used by jarvis-inference.

OpenAI-compatible ``POST /v1/audio/transcriptions``. Uploaded audio is converted
to 16 kHz mono WAV with FFmpeg, transcribed by ``whisper-cli``, and returned as
JSON/text/SRT/VTT. Models are mounted, never baked into the image.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response

API_KEY = os.getenv("WHISPER_SERVER_API_KEY", "").strip()
WHISPER_BIN = os.getenv("WHISPER_BIN", "whisper-cli")
WHISPER_MODEL_PATH = os.getenv("WHISPER_MODEL_PATH", "").strip()
FFMPEG_BIN = os.getenv("FFMPEG_BIN", "ffmpeg")
TIMEOUT_SECONDS = float(os.getenv("WHISPER_TIMEOUT_SECONDS", "1800"))
MAX_UPLOAD_BYTES = 100 * 1024 * 1024

app = FastAPI(title="Lumora whisper engine", version="0.1.0")


def _available() -> bool:
    return (
        bool(shutil.which(WHISPER_BIN))
        and bool(WHISPER_MODEL_PATH)
        and Path(WHISPER_MODEL_PATH).is_file()
    )


def _check_auth(authorization: str | None) -> None:
    if not API_KEY:
        return
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not hmac.compare_digest(supplied, API_KEY):
        raise HTTPException(status_code=401, detail="invalid API key")


@app.get("/health")
def health() -> dict[str, object]:
    available = _available()
    return {
        "status": "ok" if available else "degraded",
        "engine": "whisper.cpp",
        "model": Path(WHISPER_MODEL_PATH).name if WHISPER_MODEL_PATH else None,
        "available": available,
        "detail": None
        if available
        else "whisper-cli binary or WHISPER_MODEL_PATH is not available",
    }


def _work_paths(workdir: Path, filename: str) -> tuple[Path, Path]:
    """Distinct upload and converted-audio paths (FFmpeg refuses input == output)."""
    suffix = Path(filename or "").suffix or ".bin"
    return workdir / f"upload{suffix}", workdir / "converted.wav"


def _convert(source: Path, output: Path) -> None:
    result = subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0 or not output.is_file():
        raise HTTPException(
            status_code=422, detail=f"audio conversion failed: {result.stderr[:300]}"
        )


def _parse_segments(data: dict) -> list[dict[str, object]]:
    raw = data.get("transcription") or data.get("segments") or []
    segments: list[dict[str, object]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        offsets = item.get("offsets") or {}
        timestamps = item.get("timestamps") or {}
        start_ms = offsets.get("from")
        end_ms = offsets.get("to")
        if start_ms is None:
            start_ms = item.get("start_ms")
        if end_ms is None:
            end_ms = item.get("end_ms")
        if start_ms is None and isinstance(timestamps, dict):
            start_ms = timestamps.get("from_ms")
        if end_ms is None and isinstance(timestamps, dict):
            end_ms = timestamps.get("to_ms")
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        segments.append(
            {
                "id": index,
                "start": round(float(start_ms or 0) / 1000.0, 3),
                "end": round(float(end_ms or 0) / 1000.0, 3),
                "text": text,
            }
        )
    return segments


def _timestamp(seconds: float, *, comma: bool) -> str:
    millis = int(round(max(0.0, seconds) * 1000))
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, ms = divmod(remainder, 1000)
    sep = "," if comma else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def _srt(segments: list[dict[str, object]]) -> str:
    blocks = []
    for index, segment in enumerate(segments, start=1):
        blocks.append(
            f"{index}\n{_timestamp(float(segment['start']), comma=True)} --> "
            f"{_timestamp(float(segment['end']), comma=True)}\n{segment['text']}\n"
        )
    return "\n".join(blocks)


def _vtt(segments: list[dict[str, object]]) -> str:
    blocks = ["WEBVTT\n"]
    for segment in segments:
        blocks.append(
            f"{_timestamp(float(segment['start']), comma=False)} --> "
            f"{_timestamp(float(segment['end']), comma=False)}\n{segment['text']}\n"
        )
    return "\n".join(blocks)


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("whisper-local"),
    language: str | None = Form(default=None),
    prompt: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float | None = Form(default=None),
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    if not _available():
        raise HTTPException(
            status_code=503,
            detail=(
                "whisper.cpp is not available: install whisper-cli and set "
                "WHISPER_MODEL_PATH to a ggml model"
            ),
        )
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="file is required")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="audio file is too large")

    with tempfile.TemporaryDirectory(prefix="lumora-whisper-") as raw_dir:
        workdir = Path(raw_dir)
        source, wav = _work_paths(workdir, file.filename or "")
        source.write_bytes(data)
        await asyncio.to_thread(_convert, source, wav)
        prefix = workdir / "result"
        command = [
            WHISPER_BIN,
            "-m",
            WHISPER_MODEL_PATH,
            "-f",
            str(wav),
            "-oj",
            "-of",
            str(prefix),
        ]
        if language:
            command.extend(["-l", language])
        if prompt:
            command.extend(["--prompt", prompt])
        try:
            result = await asyncio.to_thread(
                subprocess.run,
                command,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(status_code=504, detail="whisper.cpp timed out") from exc
        json_path = prefix.with_suffix(".json")
        if result.returncode != 0 or not json_path.is_file():
            raise HTTPException(
                status_code=502, detail=f"whisper.cpp failed: {result.stderr[:400]}"
            )
        payload = json.loads(json_path.read_text(encoding="utf-8"))

    segments = _parse_segments(payload)
    text = " ".join(str(segment["text"]) for segment in segments).strip()
    if not text:
        text = str(payload.get("text") or "").strip()
    duration = float(segments[-1]["end"]) if segments else 0.0
    language_out = str(payload.get("language") or language or "en")

    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "srt":
        return Response(content=_srt(segments), media_type="application/x-subrip")
    if response_format == "vtt":
        return Response(content=_vtt(segments), media_type="text/vtt")
    if response_format == "verbose_json":
        return JSONResponse(
            {
                "task": "transcribe",
                "language": language_out,
                "duration": duration,
                "text": text,
                "segments": segments,
            }
        )
    return JSONResponse({"text": text, "language": language_out, "duration": duration})
