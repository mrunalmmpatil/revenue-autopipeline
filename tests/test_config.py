"""Config and .env integration tests — keys must resolve from the .env FILE,
not just from process environment variables, and must never leak into dumps."""

import pytest
from typer.testing import CliRunner

from autopipeline.cli import app
from autopipeline.config import AppConfig, LLMConfig


class TestLLMConfig:
    def test_provider_base_urls(self):
        assert "openrouter.ai" in LLMConfig(provider="openrouter").resolved_base_url()
        assert "groq.com" in LLMConfig(provider="groq").resolved_base_url()

    def test_explicit_base_url_wins(self):
        config = LLMConfig(base_url="http://localhost:8080/v1")
        assert config.resolved_base_url() == "http://localhost:8080/v1"

    def test_explicit_key_beats_env_var(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
        assert LLMConfig(api_key="direct-key").resolve_api_key() == "direct-key"

    def test_env_var_key(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
        assert LLMConfig().resolve_api_key() == "env-key"

    def test_no_key_resolves_none(self):
        assert LLMConfig().resolve_api_key() is None  # conftest clears the env


class TestDotenvIntegration:
    """The documented flow: paste the key into .env, pick a model, done."""

    def test_openrouter_key_and_model_from_env_file(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text(
            "OPENROUTER_API_KEY=sk-or-test123\n"
            "AUTOPIPELINE_LLM__MODEL=anthropic/claude-sonnet-4.5\n"
        )
        monkeypatch.chdir(tmp_path)
        config = AppConfig()
        assert config.llm.api_key == "sk-or-test123"
        assert config.llm.resolve_api_key() == "sk-or-test123"
        assert config.llm.model == "anthropic/claude-sonnet-4.5"

    def test_groq_key_from_env_file(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text(
            "GROQ_API_KEY=gsk-test\nAUTOPIPELINE_LLM__PROVIDER=groq\n"
        )
        monkeypatch.chdir(tmp_path)
        config = AppConfig()
        assert config.llm.provider == "groq"
        assert config.llm.resolve_api_key() == "gsk-test"

    def test_wrong_provider_key_is_not_adopted(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text(
            "GROQ_API_KEY=gsk-test\nAUTOPIPELINE_LLM__PROVIDER=openrouter\n"
        )
        monkeypatch.chdir(tmp_path)
        assert AppConfig().llm.resolve_api_key() is None

    def test_explicit_llm_key_wins_over_provider_key(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text(
            "OPENROUTER_API_KEY=sk-provider\nAUTOPIPELINE_LLM__API_KEY=sk-explicit\n"
        )
        monkeypatch.chdir(tmp_path)
        assert AppConfig().llm.resolve_api_key() == "sk-explicit"

    def test_fallback_model_from_env_file(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text(
            "AUTOPIPELINE_LLM__MODEL=nvidia/nemotron-3-super-120b-a12b:free\n"
            "AUTOPIPELINE_LLM__FALLBACK_MODEL=openai/gpt-oss-120b:free\n"
        )
        monkeypatch.chdir(tmp_path)
        config = AppConfig()
        assert config.llm.model == "nvidia/nemotron-3-super-120b-a12b:free"
        assert config.llm.fallback_model == "openai/gpt-oss-120b:free"

    def test_kill_switch_from_env_file(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("AUTOPIPELINE_LLM__ENABLED=false\n")
        monkeypatch.chdir(tmp_path)
        assert AppConfig().llm.enabled is False

    def test_raw_key_fields_never_in_dump(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("OPENROUTER_API_KEY=sk-secret\n")
        monkeypatch.chdir(tmp_path)
        dump = AppConfig().model_dump(mode="json")
        assert "openrouter_api_key" not in dump
        assert "groq_api_key" not in dump


class TestClientConstruction:
    def test_base_url_model_and_missing_key(self):
        from autopipeline.agent.client import LLMClient

        client = LLMClient(LLMConfig(api_key="k", model="vendor/model-x"))
        assert client.model_id == "vendor/model-x"
        assert "openrouter.ai" in str(client._client.base_url)
        with pytest.raises(ValueError, match="No API key"):
            LLMClient(LLMConfig())


class TestLLMCheckCommand:
    def test_no_key_exits_nonzero_with_hint(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)  # no .env here; conftest cleared env vars
        result = CliRunner().invoke(app, ["llm-check"])
        assert result.exit_code == 1
        assert "No API key" in result.output

    def test_disabled_exits_nonzero(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("AUTOPIPELINE_LLM__ENABLED=false\n")
        monkeypatch.chdir(tmp_path)
        result = CliRunner().invoke(app, ["llm-check"])
        assert result.exit_code == 1
        assert "disabled" in result.output

    def test_reports_config(self, tmp_path, monkeypatch):
        (tmp_path / ".env").write_text("AUTOPIPELINE_LLM__MODEL=vendor/model-x\n")
        monkeypatch.chdir(tmp_path)
        result = CliRunner().invoke(app, ["llm-check"])
        assert "vendor/model-x" in result.output
        assert "openrouter" in result.output
