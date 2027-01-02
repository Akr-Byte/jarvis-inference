"""Optional local ONNX-format text embedding service (one worker, lazy model)."""

import asyncio
import gc
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from tokenizers import Tokenizer

ENGINE = os.getenv("EMBEDDING_ENGINE", "onnx")
MODEL_DIR = Path(os.getenv("EMBEDDING_MODEL_DIR", "/models/embedding-onnx"))
MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "local-embedding")
THREADS = max(1, int(os.getenv("EMBEDDING_THREADS", "1")))
BATCH = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "8")))
TOKENS = max(1, int(os.getenv("EMBEDDING_MAX_TOKENS", "512")))
IDLE = max(0, int(os.getenv("EMBEDDING_IDLE_SECONDS", "300")))
_lock = asyncio.Lock()
_runtime = None
_last_used = 0.0


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]


def load():
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=TOKENS)
    tokenizer.enable_padding()
    model = str(MODEL_DIR / "model.onnx")
    if ENGINE == "onnx":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )
        names = [item.name for item in session.get_inputs()]
        outputs = [item.name for item in session.get_outputs()]

        def run(inputs):
            return dict(zip(outputs, session.run(None, {k: inputs[k] for k in names}), strict=True))

    elif ENGINE == "openvino":
        import openvino as ov

        core = ov.Core()
        compiled = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": THREADS})
        names = [item.get_any_name() for item in compiled.inputs]

        def run(inputs):
            result = compiled({k: inputs[k] for k in names})
            return {item.get_any_name(): np.asarray(result[item]) for item in compiled.outputs}

    else:
        raise ValueError("Unsupported EMBEDDING_ENGINE")
    return tokenizer, run


def encode(runtime, texts):
    tokenizer, run = runtime
    result = []
    for start in range(0, len(texts), BATCH):
        encoded = tokenizer.encode_batch(texts[start : start + BATCH])
        inputs = {
            "input_ids": np.asarray([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([e.type_ids for e in encoded], dtype=np.int64),
        }
        outputs = run(inputs)
        if "sentence_embedding" in outputs:
            vectors = outputs["sentence_embedding"]
        else:
            hidden = outputs.get("last_hidden_state")
            if hidden is None:
                raise ValueError("Model must export sentence_embedding or last_hidden_state")
            mask = inputs["attention_mask"][..., None]
            vectors = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        if vectors.ndim != 2 or vectors.shape[0] != len(encoded):
            raise ValueError("Invalid embedding output shape")
        vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        result.extend(vectors.tolist())
    return result


async def run_blocking(fn, *args):
    """Keep the worker lease until native inference actually finishes on disconnect."""
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


async def reap():
    global _runtime
    while True:
        await asyncio.sleep(max(1, min(IDLE, 30)))
        if IDLE and _runtime is not None and not _lock.locked():
            async with _lock:
                if time.monotonic() - _last_used >= IDLE:
                    _runtime = None
                    gc.collect()


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(reap())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": ENGINE,
        "loaded": _runtime is not None,
        "model_present": (MODEL_DIR / "model.onnx").is_file()
        and (MODEL_DIR / "tokenizer.json").is_file(),
    }


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingRequest):
    global _runtime, _last_used
    if req.model != MODEL_ID:
        raise HTTPException(400, "Unknown model")
    texts = [req.input] if isinstance(req.input, str) else req.input
    if not texts or len(texts) > BATCH or any(len(t) > 65536 for t in texts):
        raise HTTPException(400, "Invalid batch size")
    if _lock.locked():
        raise HTTPException(429, "Embedding worker busy")
    async with _lock:
        try:
            if _runtime is None:
                _runtime = await run_blocking(load)
            vectors = await run_blocking(encode, _runtime, texts)
        except Exception as exc:
            raise HTTPException(503, "Embedding engine unavailable") from exc
        finally:
            # Refresh on cancellation too: native inference may have completed
            # in the worker thread even though the client went away.
            _last_used = time.monotonic()
    return {
        "object": "list",
        "model": MODEL_ID,
        "data": [
            {"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)
        ],
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }
