import autopipeline
from autopipeline.config import AppConfig


def test_version():
    assert autopipeline.__version__ == "0.1.0"


def test_default_config_offline(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("AUTOPIPELINE_LLM__API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # a real key in the repo's .env must not leak in
    cfg = AppConfig()
    assert cfg.run.seed == 42
    assert cfg.llm.provider in ("openrouter", "groq")
    assert cfg.llm.resolve_api_key() is None
    assert cfg.llm.resolved_base_url().startswith("https://")


def test_config_overrides():
    cfg = AppConfig(llm={"provider": "groq", "api_key": "test-key"}, run={"seed": 7})
    assert cfg.run.seed == 7
    assert cfg.llm.resolve_api_key() == "test-key"
    assert cfg.llm.resolved_base_url() == "https://api.groq.com/openai/v1"
