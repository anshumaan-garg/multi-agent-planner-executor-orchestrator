"""Adapting to whatever model is loaded, based on its name.

Local models disagree about how they expose reasoning. Some put it in a
``reasoning_content`` field on each chunk; some wrap it in ``<think>`` tags inside
the ordinary content; some emit none at all. They also disagree about whether
tool calling and JSON-schema-constrained output work at all.

Rather than hard-coding one model, a profile is looked up from the model id. The
patterns below are matched against a normalised name, most specific first.

Adding a model is one line. An unrecognised model is not a failure: it falls back
to ``auto``, which watches for a reasoning field *and* runs the content through
the tag parser. A tag parser over content with no tags is a pass-through, so the
safe default costs nothing and works on models that did not exist when this was
written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

__all__ = [
    "ModelProfile",
    "PROFILES",
    "RAM_PRESETS",
    "normalise_model_name",
    "profile_for",
]


@dataclass(frozen=True)
class ModelProfile:
    """How one family of models behaves."""

    #: "field"  -- reasoning arrives in its own field on each chunk
    #: "tag"    -- reasoning is wrapped in <tag> inside the content stream
    #: "none"   -- this model does not reason out loud
    #: "auto"   -- unknown; watch for both
    thinking: str = "auto"
    tag: str = "think"
    #: Some servers strip the opening tag and only send the closing one.
    thinking_starts_open: bool = False
    #: None means "not verified" -- try native tool calling, fall back if it fails.
    supports_tools: bool | None = None
    supports_json_schema: bool = True
    #: gpt-oss speaks the harmony response format, which needs its own handling.
    harmony: bool = False
    context_window: int = 32_768
    label: str = "unknown"
    notes: str = ""
    #: Text that turns thinking off for one turn, for a server with no request
    #: setting for it (LM Studio). Qwen3's is "/no_think". None: no such switch.
    no_think_switch: str | None = None

    @property
    def uses_reasoning_field(self) -> bool:
        """Whether to read a separate reasoning field off each chunk.

        True for anything that reasons at all, including tag-based models. That
        is not redundancy: LM Studio parses qwen3's <think> tags server-side in
        recent versions and delivers the result in ``reasoning_content``, with
        the content stream carrying only the answer. A profile that trusted
        "qwen3 means tags" would read nothing and leave the thinking panel empty
        -- the most visible feature of the planner, silently broken by a server
        upgrade.

        Reading a field that is absent costs nothing, so both paths always run.
        """
        return self.thinking != "none"

    @property
    def uses_tag_parser(self) -> bool:
        return self.thinking in ("tag", "auto")

    @property
    def emits_thinking(self) -> bool:
        return self.thinking != "none"

    def describe(self) -> str:
        tools = {True: "tools", False: "no tools", None: "tools untested"}[self.supports_tools]
        return (
            f"{self.label}: thinking={self.thinking}"
            f"{'/' + self.tag if self.uses_tag_parser else ''}, {tools}, "
            f"{'json schema' if self.supports_json_schema else 'no json schema'}, "
            f"ctx {self.context_window // 1024}k"
        )


_REASONING_FIELD = ModelProfile(thinking="field", supports_tools=True)
_REASONING_TAG = ModelProfile(thinking="tag", supports_tools=True)
_NO_REASONING = ModelProfile(thinking="none", supports_tools=True)


#: Matched as substrings against the normalised model name, in order.
#: Put the specific before the general -- "phi-4-reasoning" must beat "phi-4".
PROFILES: tuple[tuple[str, ModelProfile], ...] = (
    (
        "gpt-oss",
        replace(
            _REASONING_FIELD,
            harmony=True,
            context_window=131_072,
            label="gpt-oss",
            notes="Reasoning channel with adjustable effort. 20b needs roughly 13GB.",
        ),
    ),
    (
        "qwen3",
        replace(
            _REASONING_TAG,
            context_window=32_768,
            label="qwen3",
            no_think_switch="/no_think",
            notes="Clean think tags, reliable structured output. Good default on 16GB.",
        ),
    ),
    ("qwq", replace(_REASONING_TAG, context_window=32_768, label="qwq")),
    (
        "deepseek-r1",
        replace(
            _REASONING_TAG,
            supports_tools=False,
            context_window=65_536,
            label="deepseek-r1",
            notes="Strong reasoning, unreliable tool calling -- uses the next-action fallback.",
        ),
    ),
    ("magistral", replace(_REASONING_TAG, context_window=40_960, label="magistral")),
    (
        "phi-4-reasoning",
        replace(_REASONING_TAG, context_window=32_768, label="phi-4-reasoning"),
    ),
    ("glm-z1", replace(_REASONING_TAG, context_window=32_768, label="glm-z1")),
    ("exaone-deep", replace(_REASONING_TAG, context_window=32_768, label="exaone-deep")),
    ("nemotron", replace(_REASONING_TAG, context_window=131_072, label="nemotron")),
    ("granite", replace(_NO_REASONING, context_window=131_072, label="granite")),
    ("phi-4", replace(_NO_REASONING, context_window=16_384, label="phi-4")),
    ("glm-4", replace(_NO_REASONING, context_window=131_072, label="glm-4")),
    ("llama-3", replace(_NO_REASONING, context_window=131_072, label="llama-3")),
    ("llama3", replace(_NO_REASONING, context_window=131_072, label="llama-3")),
    ("mistral", replace(_NO_REASONING, context_window=32_768, label="mistral")),
    ("mixtral", replace(_NO_REASONING, context_window=32_768, label="mixtral")),
    ("gemma", replace(_NO_REASONING, context_window=8_192, label="gemma")),
    ("qwen2.5", replace(_NO_REASONING, context_window=32_768, label="qwen2.5")),
)

UNKNOWN = ModelProfile(
    label="unknown",
    notes="No profile matched; watching for both a reasoning field and think tags.",
)

_STRIP_SUFFIXES = (
    "-gguf",
    "-mlx",
    "-awq",
    "-gptq",
    "-4bit",
    "-8bit",
    "-6bit",
    "-instruct",
    "-it",
    "-chat",
)

_SIZE_SUFFIX = re.compile(r"-\d+(\.\d+)?b$")


def normalise_model_name(model: str) -> str:
    """Reduce a provider-specific model id to something matchable.

    ``lmstudio-community/Qwen3-8B-GGUF`` and ``qwen3:8b`` both need to land on
    the same profile.
    """
    name = model.strip().lower()
    name = name.split("/")[-1]  # drop the org prefix
    name = name.split(":")[0]  # drop the ollama tag
    name = name.replace("_", "-")

    changed = True
    while changed:
        changed = False
        for suffix in _STRIP_SUFFIXES:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                changed = True
        stripped = _SIZE_SUFFIX.sub("", name)
        if stripped != name:
            name, changed = stripped, True

    return name.strip("-")


def profile_for(model: str) -> ModelProfile:
    """The behaviour profile for a model id, falling back to safe auto-detection."""
    name = normalise_model_name(model)
    for pattern, profile in PROFILES:
        if pattern in name:
            return profile
    return UNKNOWN


#: Sensible starting points by unified-memory size, for the .env presets.
#:
#: Apple Silicon shares one pool between CPU and GPU, so the model competes with
#: the OS, a browser, and both dev servers. These leave roughly 6GB for
#: everything that is not the model, and prefer a 32k context over a longer one
#: because KV cache comes out of the same budget.
RAM_PRESETS: dict[str, dict[str, object]] = {
    "16gb": {
        "planner_model": "qwen3:8b",
        "executor_model": "qwen3:8b",
        "context_window": 32_768,
        "llm_concurrency": 1,
        "notes": "Safe everywhere. One 8B model shared by both services, no swapping.",
    },
    "24gb": {
        "planner_model": "qwen3:14b",
        "executor_model": "qwen3:8b",
        "context_window": 32_768,
        "llm_concurrency": 1,
        "notes": "Better planning quality with room for the browser and both dev servers.",
    },
    "32gb": {
        "planner_model": "gpt-oss:20b",
        "executor_model": "qwen3:14b",
        "context_window": 65_536,
        "llm_concurrency": 2,
        "notes": "Comfortable headroom; two concurrent model calls are safe.",
    },
}
