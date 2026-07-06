"""Application configuration.

Priority (highest wins): init kwargs > environment variables > .env file
> configs/default.yaml > code defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
}

PROVIDER_KEY_ENV_VARS: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "groq": "GROQ_API_KEY",
}


class LLMConfig(BaseModel):
    enabled: bool = True
    provider: Literal["openrouter", "groq"] = "openrouter"
    base_url: str | None = None  # derived from provider when None
    api_key: str | None = None  # falls back to provider env var when None
    # Free-tier OpenRouter auto-router by default (no credits required; rate-limited).
    # configs/default.yaml can override; set AUTOPIPELINE_LLM__MODEL for a paid one.
    model: str = "openrouter/free"
    # Tried when the primary model fails (transport error, rate limit, or rejected
    # output), before giving up and using the rule-based planner.
    fallback_model: str | None = None
    timeout_s: float = Field(30.0, gt=0)
    max_tokens: int = Field(2000, gt=0)
    send_sample_rows: bool = False

    def resolved_base_url(self) -> str:
        return self.base_url or PROVIDER_BASE_URLS[self.provider]

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        return os.environ.get(PROVIDER_KEY_ENV_VARS[self.provider]) or None


class RunConfig(BaseModel):
    seed: int = 42
    artifacts_dir: Path = Path("artifacts")
    target_column: str | None = None
    business_context: str | None = None
    # Report theme override. None = adaptive: the business-report LLM picks a
    # theme suited to the company/dataset, else keyword rules, else "classic".
    theme: Literal["classic", "forest", "ember"] | None = None


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AUTOPIPELINE_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        yaml_file="configs/default.yaml",
        extra="ignore",
    )

    llm: LLMConfig = LLMConfig()
    run: RunConfig = RunConfig()

    # Provider keys are conventionally unprefixed (OPENROUTER_API_KEY=...), so
    # they need explicit aliases to be read from the environment AND the .env
    # file. excluded=True keeps them out of every model_dump (e.g. the run
    # manifest) — the redacted copy lives on llm.api_key.
    openrouter_api_key: str | None = Field(
        None, validation_alias="OPENROUTER_API_KEY", exclude=True
    )
    groq_api_key: str | None = Field(None, validation_alias="GROQ_API_KEY", exclude=True)

    @model_validator(mode="after")
    def _adopt_provider_key(self) -> AppConfig:
        if not self.llm.api_key:
            key = {
                "openrouter": self.openrouter_api_key,
                "groq": self.groq_api_key,
            }.get(self.llm.provider)
            if key:
                self.llm.api_key = key
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )
