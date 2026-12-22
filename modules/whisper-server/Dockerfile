# syntax=docker/dockerfile:1
ARG WHISPER_CPP_REF=master

FROM python:3.12-slim AS whisper-build
ARG WHISPER_CPP_REF
RUN apt-get update \
    && apt-get install -y --no-install-recommends git cmake build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${WHISPER_CPP_REF}" https://github.com/ggml-org/whisper.cpp /src
WORKDIR /src
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DWHISPER_BUILD_TESTS=OFF \
      -DWHISPER_BUILD_EXAMPLES=ON \
    && cmake --build build -j --config Release

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install "fastapi==0.168.0" "uvicorn[standard]==0.56.0" "pydantic==2.14.4" "python-multipart>=0.0.9"

COPY --from=whisper-build /src/build/bin/whisper-cli /usr/local/bin/whisper-cli
COPY --from=whisper-build /src/build/bin/libwhisper.so* /usr/local/lib/
COPY --from=whisper-build /src/build/bin/libggml*.so* /usr/local/lib/
RUN ldconfig

WORKDIR /app
COPY server.py ./

RUN useradd --create-home --uid 10001 whisper \
    && chown -R whisper:whisper /app
USER whisper

EXPOSE 8080
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
