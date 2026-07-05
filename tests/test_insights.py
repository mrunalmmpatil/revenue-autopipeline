"""Insights tests: LLM path (mocked), hallucination rejection, template fallback."""

import json

import pytest

from autopipeline.config import LLMConfig
from autopipeline.insights import generate_insights, template_insights
from autopipeline.schemas import Fact, FactSheet, validate_insights


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, system: str, user: str, model: str | None = None) -> str:
        self.calls.append((system, user, model))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(scope="module")
def fact_sheet() -> FactSheet:
    return FactSheet(
        facts=[
            Fact(id="target_mean", kind="target", statement="Mean revenue is 100.", value=100.0),
            Fact(id="target_std", kind="target", statement="Std is 20.", value=20.0),
            Fact(
                id="corr_passenger_count",
                kind="correlation",
                statement="'passenger_count' correlates +0.70 with revenue.",
                value=0.7,
            ),
            Fact(
                id="group_region_top",
                kind="group_revenue",
                statement="'Caribbean' has the highest mean revenue (120.00).",
                value=120.0,
            ),
            Fact(
                id="group_region_bottom",
                kind="group_revenue",
                statement="'Baltic' has the lowest mean revenue (80.00).",
                value=80.0,
            ),
            Fact(id="dq_rows", kind="data_quality", statement="990 rows after cleaning.", value=990.0),
            Fact(id="model_best", kind="model", statement="Best model is random_forest (R² 0.95).", value=0.95),
            Fact(id="imp_massage_revenue", kind="importance", statement="'massage_revenue' importance 0.4.", value=0.4),
        ]
    )


@pytest.fixture()
def llm_config() -> LLMConfig:
    return LLMConfig(enabled=True, api_key="test-key")


def valid_report_json() -> str:
    return json.dumps(
        {
            "executive_summary": "Revenue averages 100 with Caribbean leading.",
            "insights": [
                {
                    "title": "Caribbean leads",
                    "body": "Caribbean voyages earn the most on average.",
                    "kind": "finding",
                    "supporting_fact_ids": ["group_region_top"],
                },
                {
                    "title": "Passengers drive revenue",
                    "body": "Passenger count is the strongest correlate.",
                    "kind": "finding",
                    "supporting_fact_ids": ["corr_passenger_count"],
                },
                {
                    "title": "Focus marketing on high seasons",
                    "body": "Consider shifting inventory toward stronger segments.",
                    "kind": "recommendation",
                    "supporting_fact_ids": [],
                },
            ],
            "data_quality_notes": ["990 rows after cleaning."],
            "model_summary": "random_forest performed best.",
        }
    )


class TestLLMPath:
    def test_valid_report_accepted(self, fact_sheet, llm_config):
        client = FakeClient([valid_report_json()])
        report, provenance = generate_insights(fact_sheet, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 1
        assert len(report.insights) == 3
        assert validate_insights(report, fact_sheet) == []

    def test_hallucinated_fact_id_rejected(self, fact_sheet, llm_config):
        bad = json.loads(valid_report_json())
        bad["insights"][0]["supporting_fact_ids"] = ["made_up_fact_42"]
        client = FakeClient([json.dumps(bad), json.dumps(bad)])
        report, provenance = generate_insights(fact_sheet, llm_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "semantic_check_failed"
        # corrective retry quoted the unknown id back to the model
        assert "made_up_fact_42" in client.calls[1][1]
        # and the template took over with only valid citations
        assert validate_insights(report, fact_sheet) == []

    def test_hallucination_then_corrected(self, fact_sheet, llm_config):
        bad = json.loads(valid_report_json())
        bad["insights"][0]["supporting_fact_ids"] = ["nope"]
        client = FakeClient([json.dumps(bad), valid_report_json()])
        report, provenance = generate_insights(fact_sheet, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 2

    def test_finding_without_citation_rejected(self, fact_sheet, llm_config):
        bad = json.loads(valid_report_json())
        bad["insights"][0]["supporting_fact_ids"] = []
        client = FakeClient([json.dumps(bad), json.dumps(bad)])
        _, provenance = generate_insights(fact_sheet, llm_config, client=client)
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "semantic_check_failed"


class TestTemplateFallback:
    def test_llm_disabled_uses_template(self, fact_sheet):
        report, provenance = generate_insights(fact_sheet, LLMConfig(enabled=False))
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "llm_disabled"
        assert len(report.insights) >= 3
        assert validate_insights(report, fact_sheet) == []

    def test_template_grounds_every_finding(self, fact_sheet):
        report = template_insights(fact_sheet)
        known = fact_sheet.ids()
        for insight in report.insights:
            if insight.kind == "finding":
                assert insight.supporting_fact_ids
                assert set(insight.supporting_fact_ids) <= known

    def test_template_covers_major_sections(self, fact_sheet):
        report = template_insights(fact_sheet)
        titles = [i.title for i in report.insights]
        assert "Revenue at a glance" in titles
        assert "Strongest revenue drivers" in titles
        assert "Segment performance" in titles
        assert "Model performance" in titles
        assert report.executive_summary
        assert report.model_summary
        assert report.data_quality_notes

    def test_template_with_minimal_facts(self):
        sheet = FactSheet(
            facts=[Fact(id="target_mean", kind="target", statement="Mean is 5.", value=5.0)]
        )
        report = template_insights(sheet)
        assert len(report.insights) >= 3
        assert validate_insights(report, sheet) == []

    def test_template_with_empty_fact_sheet(self):
        sheet = FactSheet()
        report = template_insights(sheet)
        assert len(report.insights) >= 3
        assert all(i.kind != "finding" for i in report.insights)
        assert validate_insights(report, sheet) == []

    def test_template_deterministic(self, fact_sheet):
        assert (
            template_insights(fact_sheet).model_dump()
            == template_insights(fact_sheet).model_dump()
        )
