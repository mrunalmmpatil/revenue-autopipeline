import pandas as pd
import pytest

from autopipeline.profiling import build_profile
from autopipeline.schemas import DataProfile
from autopipeline.synth import generate


@pytest.fixture(scope="session")
def synth_df() -> pd.DataFrame:
    return generate(n_rows=1000, seed=42)


@pytest.fixture(scope="session")
def synth_profile(synth_df) -> DataProfile:
    return build_profile(synth_df)


@pytest.fixture(autouse=True)
def no_llm_env(monkeypatch):
    """Guarantee tests never see real API keys or LLM env overrides."""
    for var in (
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "AUTOPIPELINE_LLM__API_KEY",
        "AUTOPIPELINE_LLM__ENABLED",
        "AUTOPIPELINE_LLM__PROVIDER",
        "AUTOPIPELINE_LLM__MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
