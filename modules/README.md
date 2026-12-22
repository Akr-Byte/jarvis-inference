# Optional media engines

These services host model execution for the gateway's passthrough audio
surfaces. They are built and run by `docker-compose.yml` under the `audio`
profile; the gateway itself never loads their models.

| Module | Gateway route | API | Engines |
|---|---|---|---|
| `tts-server` | `audio_speech` | `POST /v1/audio/speech` | Piper (model mounted), espeak-ng fallback |
| `whisper-server` | `audio_transcription` | `POST /v1/audio/transcriptions` | whisper.cpp (`whisper-cli`) |

Both expose `GET /health` and require a Bearer key only when their
`*_SERVER_API_KEY` is set.

Models are mounted from the host, never baked into images:

- Piper voice: set `PIPER_MODEL_PATH` (e.g. `/models/piper/en_US-amy.onnx`).
- whisper.cpp model: set `WHISPER_MODEL_PATH` (e.g. `/models/whisper/ggml-base.en.bin`).

FFmpeg video composition is intentionally **not** here; it belongs to media
production services such as Lumora.
