"""Decision-ladder tests with a scripted fake client — no network, ever."""

import json

import pytest

from autopipeline.agent.client import LLMError, LLMTimeoutError
from autopipeline.agent.fallback import build_cleaning_plan, build_modeling_plan
from autopipeline.agent.planner import extract_json, plan_cleaning, plan_modeling
from autopipeline.agent.prompts import (
    cleaning_plan_prompts,
    insights_prompts,
    modeling_plan_prompts,
)
from autopipeline.config import LLMConfig
from autopipeline.schemas import FactSheet
from autopipeline.synth import TARGET_COLUMN


class FakeClient:
    """Returns scripted responses in order; raises entries that are exceptions."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, str, str | None]] = []

    def complete(self, system: str, user: str, model: str | None = None) -> str:
        self.calls.append((system, user, model))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture()
def llm_config() -> LLMConfig:
    return LLMConfig(enabled=True, api_key="test-key", model="fake/test-model")


@pytest.fixture(scope="module")
def valid_cleaning_json(synth_profile) -> str:
    return build_cleaning_plan(synth_profile).model_dump_json()


@pytest.fixture(scope="module")
def valid_modeling_json(synth_profile) -> str:
    return build_modeling_plan(synth_profile).model_dump_json()


class TestExtractJson:
    def test_plain_object(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_markdown_fences(self):
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_surrounding_prose(self):
        assert extract_json('Here is the plan:\n{"a": 1}\nHope that helps!') == {"a": 1}

    def test_no_json_raises(self):
        with pytest.raises(ValueError, match="No JSON object"):
            extract_json("I cannot help with that.")

    def test_json_array_raises(self):
        with pytest.raises((ValueError, json.JSONDecodeError)):
            extract_json("[1, 2, 3]")


class TestLadderShortCircuits:
    def test_llm_disabled(self, synth_profile):
        plan, provenance = plan_cleaning(synth_profile, LLMConfig(enabled=False))
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "llm_disabled"
        assert provenance.attempts == 0
        assert plan.target_column == TARGET_COLUMN  # fallback plan still produced

    def test_no_api_key(self, synth_profile):
        # conftest clears every key env var, and no client is injected
        plan, provenance = plan_cleaning(synth_profile, LLMConfig(enabled=True))
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "no_api_key"
        assert plan.target_column == TARGET_COLUMN


class TestLadderHappyPath:
    def test_valid_first_attempt(self, synth_profile, llm_config, valid_cleaning_json):
        client = FakeClient([valid_cleaning_json])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 1
        assert provenance.fallback_reason is None
        assert provenance.llm_model_id == "fake/test-model"
        assert provenance.raw_response == valid_cleaning_json
        assert plan.target_column == TARGET_COLUMN

    def test_fenced_response_accepted(self, synth_profile, llm_config, valid_cleaning_json):
        client = FakeClient([f"```json\n{valid_cleaning_json}\n```"])
        _, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "llm"

    def test_modeling_plan(self, synth_profile, llm_config, valid_modeling_json):
        client = FakeClient([valid_modeling_json])
        plan, provenance = plan_modeling(synth_profile, llm_config, client=client)
        assert provenance.source == "llm"
        assert len(plan.candidate_models) >= 2


class TestCorrectiveRetry:
    def test_invalid_json_then_valid(self, synth_profile, llm_config, valid_cleaning_json):
        client = FakeClient(["not json at all", valid_cleaning_json])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 2
        # the corrective message quotes the failure and the previous response
        retry_user = client.calls[1][1]
        assert "rejected" in retry_user
        assert "not json at all" in retry_user

    def test_pydantic_invalid_then_valid(
        self, synth_profile, llm_config, valid_cleaning_json
    ):
        client = FakeClient(['{"columns": []}', valid_cleaning_json])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 2

    def test_semantic_invalid_then_valid(
        self, synth_profile, llm_config, valid_cleaning_json
    ):
        bad = json.loads(valid_cleaning_json)
        bad["columns"][0]["column"] = "no_such_column"
        client = FakeClient([json.dumps(bad), valid_cleaning_json])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 2
        assert "no_such_column" in client.calls[1][1]


class TestWholePlanFallback:
    def test_invalid_json_twice(self, synth_profile, llm_config):
        client = FakeClient(["garbage", "more garbage"])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "invalid_json"
        assert provenance.attempts == 2
        assert plan.target_column == TARGET_COLUMN  # rule engine took over

    def test_semantic_failure_twice(self, synth_profile, llm_config, valid_cleaning_json):
        bad = json.loads(valid_cleaning_json)
        bad["columns"][0]["column"] = "no_such_column"
        client = FakeClient([json.dumps(bad), json.dumps(bad)])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "semantic_check_failed"
        assert plan.target_column == TARGET_COLUMN

    def test_timeout(self, synth_profile, llm_config):
        client = FakeClient([LLMTimeoutError("timed out")])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "timeout"
        assert provenance.attempts == 1
        assert plan.target_column == TARGET_COLUMN

    def test_transport_error(self, synth_profile, llm_config):
        client = FakeClient([LLMError("connection refused")])
        plan, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "timeout"

    def test_no_retry_after_transport_error(self, synth_profile, llm_config):
        client = FakeClient([LLMError("boom"), "never used"])
        plan, _ = plan_cleaning(synth_profile, llm_config, client=client)
        assert len(client.calls) == 1


class TestModelFallback:
    @pytest.fixture()
    def two_model_config(self) -> LLMConfig:
        return LLMConfig(
            enabled=True,
            api_key="test-key",
            model="primary/model",
            fallback_model="backup/model",
        )

    def test_transport_error_tries_fallback_model(
        self, synth_profile, two_model_config, valid_cleaning_json
    ):
        client = FakeClient([LLMError("429 rate limited"), valid_cleaning_json])
        plan, provenance = plan_cleaning(synth_profile, two_model_config, client=client)
        assert provenance.source == "llm"
        assert provenance.llm_model_id == "backup/model"
        assert provenance.attempts == 2
        assert [call[2] for call in client.calls] == ["primary/model", "backup/model"]

    def test_rejected_output_exhausts_primary_then_fallback_model(
        self, synth_profile, two_model_config, valid_cleaning_json
    ):
        client = FakeClient(["garbage", "garbage", valid_cleaning_json])
        plan, provenance = plan_cleaning(synth_profile, two_model_config, client=client)
        assert provenance.source == "llm"
        assert provenance.llm_model_id == "backup/model"
        assert provenance.attempts == 3
        # corrective context resets for the fallback model
        assert "rejected" not in client.calls[2][1]

    def test_both_models_fail_uses_rule_engine(self, synth_profile, two_model_config):
        client = FakeClient([LLMError("down"), LLMError("also down")])
        plan, provenance = plan_cleaning(synth_profile, two_model_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "timeout"
        assert provenance.llm_model_id == "backup/model"
        assert plan.target_column == TARGET_COLUMN

    def test_no_fallback_model_means_single_model(self, synth_profile, llm_config):
        client = FakeClient([LLMError("down"), "never used"])
        _, provenance = plan_cleaning(synth_profile, llm_config, client=client)
        assert provenance.source == "fallback"
        assert len(client.calls) == 1


class TestUserTarget:
    def test_user_target_mismatch_is_semantic_error(
        self, synth_profile, llm_config, valid_cleaning_json
    ):
        # LLM insists on the wrong target twice -> fallback honors the user's
        client = FakeClient([valid_cleaning_json, valid_cleaning_json])
        plan, provenance = plan_cleaning(
            synth_profile, llm_config, user_target="massage_revenue", client=client
        )
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "semantic_check_failed"
        assert plan.target_column == "massage_revenue"


class TestPrompts:
    def test_schema_and_profile_embedded(self, synth_profile):
        system, user = cleaning_plan_prompts(synth_profile)
        assert "CleaningPlan" in system or "target_column" in system
        assert "no markdown" in system
        assert TARGET_COLUMN in user

    def test_samples_excluded_by_default(self, synth_profile):
        _, user = cleaning_plan_prompts(synth_profile, send_samples=False)
        assert "sample_values" not in user
        _, user_with = cleaning_plan_prompts(synth_profile, send_samples=True)
        assert "sample_values" in user_with

    def test_business_context_included(self, synth_profile):
        _, user = modeling_plan_prompts(synth_profile, business_context="cruise spa revenue")
        assert "cruise spa revenue" in user

    def test_insights_prompt_embeds_fact_sheet(self):
        sheet = FactSheet.model_validate(
            {"facts": [{"id": "target_mean", "kind": "target", "statement": "x", "value": 1.0}]}
        )
        system, user = insights_prompts(sheet)
        assert "supporting_fact_ids" in system
        assert "target_mean" in user
