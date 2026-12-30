"""Model access for both services.

    provider = make_provider("ollama", "http://localhost:11434")
    async for chunk in provider.stream(messages, model="qwen3:8b"):
        ...

The planner consumes the full stream (reasoning, tool calls, cancellation); the
executor's ``llm_*`` agents only use ``complete`` / ``complete_json``.

Which server both services use is one setting, LLM_BACKEND: see ``backend.py``.
"""

from __future__ import annotations

from typing import Any

from infinity_shared.llm.backend import (
    BACKENDS,
    DEFAULT_CLOUD_MODEL,
    Backend,
    normalise_backend,
    resolve_backend,
)
from infinity_shared.llm.base import (
    BaseProvider,
    Chunk,
    ContentDelta,
    LLMError,
    LLMTimeout,
    LLMUnavailable,
    Message,
    StreamDone,
    ThinkingDelta,
    ToolCall,
    ToolSpec,
    Usage,
    assistant,
    loads_lenient,
    system,
    user,
)
from infinity_shared.llm.lmstudio import LMStudioProvider
from infinity_shared.llm.ollama import CLOUD_URL, OllamaCloudProvider, OllamaProvider
from infinity_shared.llm.profiles import (
    PROFILES,
    RAM_PRESETS,
    ModelProfile,
    normalise_model_name,
    profile_for,
)
from infinity_shared.llm.thinking import Segment, ThinkingTagParser, strip_thinking

__all__ = [
    "BACKENDS",
    "Backend",
    "BaseProvider",
    "Chunk",
    "ContentDelta",
    "DEFAULT_CLOUD_MODEL",
    "LLMError",
    "LLMTimeout",
    "LLMUnavailable",
    "LMStudioProvider",
    "Message",
    "ModelProfile",
    "OllamaCloudProvider",
    "OllamaProvider",
    "PROFILES",
    "PROVIDERS",
    "RAM_PRESETS",
    "Segment",
    "StreamDone",
    "ThinkingDelta",
    "ThinkingTagParser",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "assistant",
    "loads_lenient",
    "make_provider",
    "normalise_backend",
    "normalise_model_name",
    "profile_for",
    "resolve_backend",
    "strip_thinking",
    "system",
    "user",
]

PROVIDERS: dict[str, type[BaseProvider]] = {
    "lmstudio": LMStudioProvider,
    "ollama": OllamaProvider,
    "ollama-cloud": OllamaCloudProvider,
}

DEFAULT_BASE_URLS = {
    "lmstudio": "http://localhost:1234",
    "ollama": "http://localhost:11434",
    "ollama-cloud": CLOUD_URL,
}


def make_provider(kind: str, base_url: str | None = None, **kwargs: Any) -> BaseProvider:
    """Build a provider by name, with that server's usual address as the default."""
    key = kind.strip().lower()
    if key not in PROVIDERS:
        known = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"unknown LLM provider {kind!r}; available: {known}")
    return PROVIDERS[key](base_url or DEFAULT_BASE_URLS[key], **kwargs)
