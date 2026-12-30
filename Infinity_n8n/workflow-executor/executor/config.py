"""Executor settings, all overridable from ``.env``.

The defaults target a 16GB Apple Silicon laptop, because that is the smallest
machine this is expected to run on and the failure mode of guessing too high is
ugly: unified memory means the model competes with the OS, the browser and both
dev servers, and overcommitting sends the machine into swap rather than producing
a clean error.
"""

from __future__ import annotations

from pathlib import Path

from infinity_shared.llm.backend import Backend, normalise_backend, resolve_backend
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

DEFAULT_MANIFEST_PATH = WORKSPACE_ROOT / "shared" / "contracts" / "agents.manifest.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EXECUTOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -- where the manifest is written ------------------------------------- #

    manifest_path: Path = Field(
        DEFAULT_MANIFEST_PATH,
        description="Generated agent manifest. The planner reads this file.",
    )

    # -- execution --------------------------------------------------------- #

    max_concurrency: int = Field(
        8, ge=1, le=64, description="Ceiling on nodes running at once across a whole run"
    )
    llm_concurrency: int = Field(
        1,
        ge=1,
        le=8,
        description=(
            "Concurrent calls allowed to the model server. Graph parallelism is "
            "authored for HTTP and file work; a foreach fanning four LLM nodes at "
            "one local server will either serialise or exhaust memory, so model "
            "calls are throttled separately from everything else."
        ),
    )
    default_node_timeout_s: float = Field(300.0, gt=0)
    http_timeout_s: float = Field(30.0, gt=0)

    # -- business domains ---------------------------------------------------- #
    #
    # One switch per domain, set here and read by both services. Turning one off
    # means the executor will not run its agents AND the planner never sees them,
    # because the manifest is generated from whatever is enabled.
    #
    # All on by default so a fresh clone works, but turning off the domains you
    # do not need measurably improves planning: every irrelevant agent is one
    # more thing the model has to read past before it gets to the useful ones.
    # Re-run `python -m executor export-manifest` after changing any of these.

    domain_fintech: bool = Field(True, description="Payments, banking, accounting, lending")
    domain_healthcare: bool = Field(True, description="Records, pharmacy, claims, telemedicine")
    domain_ecommerce: bool = Field(True, description="Catalogue, orders, storefronts")
    domain_logistics: bool = Field(True, description="Routing, shipping, inventory")
    domain_edtech: bool = Field(True, description="Assessment, content, student records")
    domain_erp: bool = Field(True, description="Oracle, Workday, SAP, NetSuite and friends")

    # Narrowing further is optional and usually unnecessary -- enabling a domain
    # almost always means wanting all of it. A comma-separated list here keeps
    # only those slices, e.g. EXECUTOR_SUBDOMAINS_FINTECH=payments,accounting.
    subdomains_fintech: str = ""
    subdomains_healthcare: str = ""
    subdomains_ecommerce: str = ""
    subdomains_logistics: str = ""
    subdomains_edtech: str = ""
    subdomains_erp: str = ""

    def known_domains(self) -> set[str]:
        return {
            name.removeprefix("domain_")
            for name in type(self).model_fields
            if name.startswith("domain_")
        }

    def enabled_domains(self) -> set[str]:
        """The domains switched on right now."""
        return {
            name.removeprefix("domain_")
            for name in type(self).model_fields
            if name.startswith("domain_") and getattr(self, name)
        }

    def enabled_areas(self) -> dict[str, set[str] | None]:
        """Domain to the subdomains wanted, where None means all of them."""
        selection: dict[str, set[str] | None] = {}
        for domain in sorted(self.enabled_domains()):
            raw = str(getattr(self, f"subdomains_{domain}", "") or "").strip()
            selection[domain] = (
                {part.strip() for part in raw.split(",") if part.strip()} if raw else None
            )
        return selection

    # -- the trust boundary ------------------------------------------------- #

    allow_python_code: bool = Field(
        True,
        description=(
            "Enables the python_code agent, which runs arbitrary Python in this "
            "process. Correct for a local single-user tool and what makes the "
            "primitive useful. Turn it off if this executor ever accepts graphs "
            "from anywhere but you."
        ),
    )

    # -- local models ------------------------------------------------------- #

    llm_backend: str | None = Field(
        None,
        validation_alias=AliasChoices("LLM_BACKEND", "llm_backend"),
        description=(
            "Shared with the planner, so it has no EXECUTOR_ prefix: ollama | "
            "ollama-cloud | lmstudio. Wins over llm_provider when set. See "
            "infinity_shared/llm/backend.py."
        ),
    )
    ollama_api_key: str | None = Field(
        None,
        validation_alias=AliasChoices("OLLAMA_API_KEY", "ollama_api_key"),
        repr=False,
        description="For ollama-cloud. Make one at https://ollama.com/settings/keys",
    )
    ollama_cloud_model: str | None = Field(
        None,
        validation_alias=AliasChoices("OLLAMA_CLOUD_MODEL", "ollama_cloud_model"),
        description="The model on ollama-cloud, for both services. Default gpt-oss:120b",
    )
    llm_provider: str = Field("ollama", description="ollama | ollama-cloud | lmstudio")
    llm_base_url: str | None = Field(
        None, description="Defaults to that provider's usual port"
    )
    llm_model: str = Field("qwen3:8b")
    llm_context_window: int = Field(
        32_768,
        description="KV cache comes out of the same memory pool as the model weights",
    )

    @field_validator("llm_backend", mode="before")
    @classmethod
    def _known_backend(cls, value: object) -> str | None:
        return normalise_backend(value if isinstance(value, str) else None)

    def backend(self) -> Backend:
        """The model server and model to use, after LLM_BACKEND is applied."""
        return resolve_backend(
            backend=self.llm_backend,
            provider=self.llm_provider,
            base_url=self.llm_base_url,
            model=self.llm_model,
            cloud_model=self.ollama_cloud_model,
            api_key=self.ollama_api_key,
        )

    # -- outward notification ----------------------------------------------- #

    run_webhook_url: str | None = Field(
        None,
        description=(
            "Optional. POSTed on every node completion, fire and forget. For "
            "integrations, not for the UI -- the UI polls GET /runs/{id}."
        ),
    )
    run_webhook_timeout_s: float = Field(
        5.0, gt=0, description="Short on purpose: a dead endpoint must never stall a run"
    )

    # -- server ------------------------------------------------------------- #

    host: str = "127.0.0.1"
    port: int = 8002
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5174"])


_settings: Settings | None = None


def get_settings() -> Settings:
    """Process-wide settings, loaded once."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def set_settings(settings: Settings) -> None:
    """Replace the settings. Tests use this; nothing else should."""
    global _settings
    _settings = settings
