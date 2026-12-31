"""ik_llama.cpp backend.

ik_llama (github.com/ikawrakow/ik_llama.cpp) is a llama.cpp fork whose
server exposes the same OpenAI-compatible surface (`/health`, `/v1/models`,
`/v1/chat/completions` with a `timings` object, `/v1/embeddings`), so the
gateway treats it as a distinct provider *type* over the shared llama.cpp
wire protocol. Keeping it a separate type lets operators pin a route to
the ik engine — and A/B it against mainline llama.cpp on the same host —
without disturbing existing `llamacpp` routes. Everything else (streaming,
token counting probe, error mapping, timings extraction) is inherited.
"""

from __future__ import annotations

from inference.backends.llamacpp import LlamaCppBackend


class IkLlamaCppBackend(LlamaCppBackend):
    name = "ik_llama.cpp"
    protocol = "openai"
    reuse_model_catalog = True
