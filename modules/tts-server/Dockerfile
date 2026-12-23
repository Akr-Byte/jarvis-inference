FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip install "fastapi==0.168.0" "uvicorn[standard]==0.56.0" "pydantic==2.14.4" "piper-tts==1.9.2"

WORKDIR /app
COPY server.py ./

RUN useradd --create-home --uid 10001 tts \
    && chown -R tts:tts /app
USER tts

EXPOSE 8080
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
