from __future__ import annotations

import asyncio
import hmac
import io
import os
from typing import Annotated

import pytesseract
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

app = FastAPI(title="Jarvis OCR", version="1.0.0")
MAX_UPLOAD = max(1, int(os.getenv("OCR_MAX_UPLOAD_MIB", "10"))) * 1024 * 1024
DEFAULT_LANG = os.getenv("OCR_DEFAULT_LANG", "eng")
API_KEY = os.getenv("OCR_API_KEY", "").strip()
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP", "TIFF", "BMP"}
Image.MAX_IMAGE_PIXELS = 25_000_000
_OCR_LOCK = asyncio.Lock()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "engine": "tesseract"}


@app.post("/ocr")
async def ocr(
    file: Annotated[UploadFile, File(...)],
    authorization: Annotated[str | None, Header()] = None,
    lang: str = DEFAULT_LANG,
) -> dict:
    if API_KEY:
        supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
        if not hmac.compare_digest(supplied, API_KEY):
            raise HTTPException(status_code=401, detail="invalid OCR API key")
    if (
        not lang
        or len(lang) > 64
        or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_+-" for c in lang)
        or lang.startswith("+")
        or lang.endswith("+")
        or "++" in lang
    ):
        raise HTTPException(status_code=400, detail="invalid OCR language code")
    raw = await file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(
            status_code=413, detail=f"file exceeds {MAX_UPLOAD // (1024 * 1024)} MiB limit"
        )
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.width * source.height > 25_000_000:
                raise HTTPException(
                    status_code=413, detail="image dimensions exceed the pixel limit"
                )
            if source.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=415, detail="unsupported image format")
            source.verify()
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413, detail="image dimensions exceed the pixel limit"
        ) from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=415, detail="invalid image file") from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail="unable to decode image") from exc
    try:
        if _OCR_LOCK.locked():
            raise HTTPException(status_code=429, detail="OCR worker is busy; retry shortly")
        async with _OCR_LOCK:
            text = await asyncio.to_thread(pytesseract.image_to_string, image, lang=lang)
    except pytesseract.TesseractNotFoundError as exc:
        raise HTTPException(status_code=503, detail="OCR engine unavailable") from exc
    return {"text": text, "language": lang, "engine": "tesseract", "characters": len(text)}
