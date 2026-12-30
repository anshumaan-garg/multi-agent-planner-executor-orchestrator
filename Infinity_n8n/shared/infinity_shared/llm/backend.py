"""Which model server to use: one setting for both services.

    LLM_BACKEND=ollama          Ollama on this machine
    LLM_BACKEND=ollama-cloud    Ollama's hosted models on ollama.com (needs OLLAMA_API_KEY)
    LLM_BACKEND=lmstudio        LM Studio on this machine

Each service also has its own provider setting (``PLANNER_LLM_PROVIDER``,
``EXECUTOR_LLM_PROVIDER``), from before there was a shared one. ``LLM_BACKEND``
wins when it is set, so moving both services between a model on the laptop and
a big one in the cloud is one line.

On the cloud both services use ``OLLAMA_CLOUD_MODEL``. The local model settings
(``PLANNER_MODEL``, ``EXECUTOR_LLM_MODEL``) are left alone for when you switch
back.

A cloud model can also be run through a local Ollama that is signed in
(``ollama signin``): keep ``LLM_BACKEND=ollama`` and set the local model setting
to the model's cloud name, which ends in ``cloud``. No API key is needed then.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "BACKENDS",
    "Backend",
    "DEFAULT_CLOUD_MODEL",
    "normalise_backend",
    "resolve_backend",
]

BACKENDS = ("ollama", "ollama-cloud", "lmstudio")

#: On the cloud list, takes tools and thinks out loud, and has its own profile.
DEFAULT_CLOUD_MODEL = "gpt-oss:120b"


@dataclass(frozen=True)
class Backend:
    """The model server and model one service will use."""

    #: A ``make_provider`` name.
    provider: str
    #: None means that server's usual address.
    base_url: str | None
    model: str
    api_key: str | None = field(default=None, repr=False)

    @property
    def cloud(self) -> bool:
        return self.provider == "ollama-cloud"


def normalise_backend(value: str | None) -> str | None:
    """An LLM_BACKEND value, checked. Empty and None both mean "not set"."""
    if value is None or not value.strip():
        return None
    key = value.strip().lower()
    if key not in BACKENDS:
        raise ValueError(
            f"LLM_BACKEND must be one of {', '.join(BACKENDS)}, not {value!r}"
        )
    return key


def resolve_backend(
    *,
    backend: str | None,
    provider: str,
    base_url: str | None,
    model: str,
    cloud_model: str | None = None,
    api_key: str | None = None,
) -> Backend:
    """Apply LLM_BACKEND to one service's own settings.

    ``provider``, ``base_url`` and ``model`` are the service's settings.
    ``cloud_model`` and ``api_key`` are OLLAMA_CLOUD_MODEL and OLLAMA_API_KEY.
    """
    own = provider.strip().lower()
    kind = normalise_backend(backend) or own
    # A base URL setting belongs to the service's own provider. After a switch
    # to another server it would point at the wrong one.
    url = base_url if kind == own else None
    if kind == "ollama-cloud":
        chosen = (cloud_model or "").strip() or DEFAULT_CLOUD_MODEL
        return Backend(kind, url, chosen, api_key or None)
    return Backend(kind, url, model)
