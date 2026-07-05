"""Business report contract tests: schema bounds, the semantic validator,
the adaptive rule-based KPI picker, and the LLM ladder integration."""

import json

import pytest
from pydantic import ValidationError

from autopipeline.agent.client import LLMError
from autopipeline.agent.prompts import business_report_prompts
from autopipeline.business import generate_business_report, select_kpis_rules
from autopipeline.config import LLMConfig
from autopipeline.schemas import (
    BusinessFinding,
    BusinessMetrics,
    BusinessReport,
    EDAResult,
    Fact,
    FactSheet,
    TopSegmentShare,
    validate_business_report,
)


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
            Fact(
                id="biz_total_revenue",
                kind="business",
                statement="Total revenue is 1,534,520 across cleaned rows.",
                value=1_534_520.0,
            ),
            Fact(
                id="biz_transactions",
                kind="business",
                statement="11,909 transactions after cleaning.",
                value=11909,
            ),
            Fact(
                id="biz_avg_transaction",
                kind="business",
                statement="Average transaction is 128.23.",
                value=128.23,
            ),
            Fact(
                id="biz_mom_growth",
                kind="business",
                statement="Latest month grew 2.1% over the previous month.",
                value=0.021,
            ),
            Fact(
                id="biz_share_Category",
                kind="business",
                statement="Top Category segment contributes 18% of revenue.",
                value=0.18,
            ),
            Fact(
                id="corr_Quantity",
                kind="correlation",
                statement="Quantity correlates 0.71 with the target.",
                value=0.71,
            ),
            Fact(
                id="model_best",
                kind="model",
                statement="Best model is random_forest.",
                value="random_forest",
            ),
            Fact(id="dq_note", kind="data_quality", statement="A note without a value."),
        ]
    )


def make_report(**overrides) -> BusinessReport:
    payload = {
        "headline": "Spend is driven by volume, not price.",
        "kpis": [
            {"fact_id": "biz_total_revenue", "label": "Total revenue"},
            {"fact_id": "biz_transactions", "label": "Transactions"},
            {"fact_id": "biz_avg_transaction", "label": "Avg transaction"},
        ],
        "findings": [
            {
                "title": f"Finding {i}",
                "body": "Grounded statement.",
                "supporting_fact_ids": ["corr_Quantity"],
            }
            for i in range(3)
        ],
        "recommendations": ["Bundle promotions.", "Rebalance stock.", "Track monthly trend."],
    }
    payload.update(overrides)
    return BusinessReport.model_validate(payload)


class TestBusinessSchemas:
    def test_valid_report_roundtrip(self):
        report = make_report()
        again = BusinessReport.model_validate_json(report.model_dump_json())
        assert again == report

    def test_finding_requires_at_least_one_citation(self):
        with pytest.raises(ValidationError):
            BusinessFinding(title="t", body="b", supporting_fact_ids=[])

    def test_kpi_count_bounds(self):
        two = [
            {"fact_id": "biz_total_revenue", "label": "a"},
            {"fact_id": "biz_transactions", "label": "b"},
        ]
        with pytest.raises(ValidationError):
            make_report(kpis=two)
        seven = [{"fact_id": f"f{i}", "label": "x"} for i in range(7)]
        with pytest.raises(ValidationError):
            make_report(kpis=seven)

    def test_recommendation_length_bounded(self):
        with pytest.raises(ValidationError):
            make_report(recommendations=["ok", "ok", "x" * 301])

    def test_headline_bounded(self):
        with pytest.raises(ValidationError):
            make_report(headline="x" * 201)

    def test_eda_result_without_business_still_parses(self):
        eda = EDAResult.model_validate({"summary_stats": {}})
        assert eda.business is None

    def test_business_metrics_share_bounds(self):
        with pytest.raises(ValidationError):
            TopSegmentShare(level="A", share=1.2)
        metrics = BusinessMetrics(
            total_revenue=100.0,
            n_transactions=10,
            avg_transaction=10.0,
            revenue_share={"region": TopSegmentShare(level="north", share=0.4)},
        )
        assert metrics.mom_growth is None


class TestValidateBusinessReport:
    def test_valid_report_passes(self, fact_sheet):
        assert validate_business_report(make_report(), fact_sheet) == []

    def test_unknown_kpi_fact_id(self, fact_sheet):
        report = make_report(
            kpis=[
                {"fact_id": "biz_total_revenue", "label": "Total revenue"},
                {"fact_id": "biz_transactions", "label": "Transactions"},
                {"fact_id": "made_up_fact", "label": "Fabricated"},
            ]
        )
        errors = validate_business_report(report, fact_sheet)
        assert len(errors) == 1
        assert "unknown fact id" in errors[0]
        assert "made_up_fact" in errors[0]

    def test_duplicate_kpi_fact_ids(self, fact_sheet):
        report = make_report(
            kpis=[
                {"fact_id": "biz_total_revenue", "label": "Total revenue"},
                {"fact_id": "biz_total_revenue", "label": "Revenue again"},
                {"fact_id": "biz_transactions", "label": "Transactions"},
            ]
        )
        errors = validate_business_report(report, fact_sheet)
        assert any("more than one KPI" in e for e in errors)

    def test_kpi_fact_without_value(self, fact_sheet):
        report = make_report(
            kpis=[
                {"fact_id": "biz_total_revenue", "label": "Total revenue"},
                {"fact_id": "biz_transactions", "label": "Transactions"},
                {"fact_id": "dq_note", "label": "Empty tile"},
            ]
        )
        errors = validate_business_report(report, fact_sheet)
        assert any("no value to display" in e for e in errors)

    def test_finding_citing_unknown_fact(self, fact_sheet):
        findings = [
            {
                "title": "Grounded",
                "body": "b",
                "supporting_fact_ids": ["corr_Quantity"],
            },
            {
                "title": "Hallucinated",
                "body": "b",
                "supporting_fact_ids": ["corr_Quantity", "ghost_fact"],
            },
            {
                "title": "Also grounded",
                "body": "b",
                "supporting_fact_ids": ["biz_mom_growth"],
            },
        ]
        errors = validate_business_report(make_report(findings=findings), fact_sheet)
        assert len(errors) == 1
        assert "Hallucinated" in errors[0]
        assert "ghost_fact" in errors[0]


@pytest.fixture()
def llm_config() -> LLMConfig:
    return LLMConfig(enabled=True, api_key="test-key")


def valid_business_json() -> str:
    return json.dumps(
        {
            "headline": "Spend is driven by volume, not price.",
            "kpis": [
                {"fact_id": "biz_total_revenue", "label": "Total revenue"},
                {"fact_id": "biz_transactions", "label": "Transactions"},
                {"fact_id": "biz_mom_growth", "label": "MoM growth"},
            ],
            "findings": [
                {
                    "title": "Quantity drives spend",
                    "body": "Quantity is the strongest correlate of spend.",
                    "supporting_fact_ids": ["corr_Quantity"],
                },
                {
                    "title": "Category concentration",
                    "body": "The top category contributes 18% of revenue.",
                    "supporting_fact_ids": ["biz_share_Category"],
                },
                {
                    "title": "Growth is positive",
                    "body": "The latest month grew 2.1% over the previous one.",
                    "supporting_fact_ids": ["biz_mom_growth"],
                },
            ],
            "recommendations": [
                "Bundle promotions to lift basket size.",
                "Rebalance stock toward top categories.",
                "Track the monthly trend for seasonality.",
            ],
        }
    )


class TestGenerateBusinessReport:
    def test_valid_report_accepted(self, fact_sheet, llm_config):
        client = FakeClient([valid_business_json()])
        report, provenance = generate_business_report(fact_sheet, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 1
        assert report is not None
        assert validate_business_report(report, fact_sheet) == []

    def test_hallucinated_kpi_gets_corrective_retry(self, fact_sheet, llm_config):
        bad = json.loads(valid_business_json())
        bad["kpis"][0]["fact_id"] = "made_up_kpi_99"
        client = FakeClient([json.dumps(bad), valid_business_json()])
        report, provenance = generate_business_report(fact_sheet, llm_config, client=client)
        assert provenance.source == "llm"
        assert provenance.attempts == 2
        # the corrective retry quoted the unknown id back to the model
        assert "made_up_kpi_99" in client.calls[1][1]

    def test_persistent_hallucination_returns_none(self, fact_sheet, llm_config):
        bad = json.loads(valid_business_json())
        bad["kpis"][0]["fact_id"] = "made_up_kpi_99"
        client = FakeClient([json.dumps(bad), json.dumps(bad)])
        report, provenance = generate_business_report(fact_sheet, llm_config, client=client)
        assert report is None  # no template fallback for the business report
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "semantic_check_failed"

    def test_transport_failure_cascades_to_fallback_model(self, fact_sheet):
        config = LLMConfig(
            enabled=True, api_key="test-key", fallback_model="fake/fallback-model"
        )
        client = FakeClient([LLMError("boom"), valid_business_json()])
        report, provenance = generate_business_report(fact_sheet, config, client=client)
        assert provenance.source == "llm"
        assert provenance.llm_model_id == "fake/fallback-model"
        assert report is not None

    def test_all_models_down_returns_none(self, fact_sheet):
        config = LLMConfig(
            enabled=True, api_key="test-key", fallback_model="fake/fallback-model"
        )
        client = FakeClient([LLMError("boom"), LLMError("boom")])
        report, provenance = generate_business_report(fact_sheet, config, client=client)
        assert report is None
        assert provenance.source == "fallback"
        assert provenance.fallback_reason == "timeout"

    def test_llm_disabled_returns_none(self, fact_sheet):
        report, provenance = generate_business_report(fact_sheet, LLMConfig(enabled=False))
        assert report is None
        assert provenance.fallback_reason == "llm_disabled"


class TestBusinessPrompts:
    def test_system_embeds_schema_and_grounding_rules(self, fact_sheet):
        system, _ = business_report_prompts(fact_sheet)
        assert "BusinessReport" in system
        assert '"headline"' in system
        assert "fact_id" in system
        assert "automatic rejection" in system

    def test_user_embeds_facts_and_context(self, fact_sheet):
        _, user = business_report_prompts(fact_sheet, business_context="UK retail chain")
        assert "UK retail chain" in user
        assert "biz_total_revenue" in user


def sheet_of(**values) -> FactSheet:
    return FactSheet(
        facts=[
            Fact(id=fact_id, kind="business", statement="s.", value=value)
            for fact_id, value in values.items()
        ]
    )


class TestSelectKpisRules:
    def test_rich_sheet_gets_core_plus_time_and_share(self, fact_sheet):
        kpis = select_kpis_rules(fact_sheet)
        assert [k.fact_id for k in kpis] == [
            "biz_total_revenue",
            "biz_transactions",
            "biz_avg_transaction",
            "biz_mom_growth",
            "biz_share_Category",
        ]
        assert kpis[3].label == "MoM growth"
        assert kpis[4].label == "Top Category share"

    def test_no_dates_falls_back_to_share(self):
        sheet = sheet_of(
            biz_total_revenue=1.0,
            biz_transactions=2.0,
            biz_avg_transaction=3.0,
            biz_share_region=0.4,
        )
        kpis = select_kpis_rules(sheet)
        assert [k.fact_id for k in kpis][-1] == "biz_share_region"
        assert kpis[-1].label == "Top region share"

    def test_no_business_facts_falls_back_to_model(self):
        sheet = sheet_of(target_mean=5.0, model_best="ridge")
        kpis = select_kpis_rules(sheet)
        assert [k.fact_id for k in kpis] == ["model_best"]
        assert kpis[0].label == "Best model"

    def test_empty_sheet_returns_no_tiles(self):
        assert select_kpis_rules(FactSheet()) == []

    def test_long_dimension_label_is_clipped(self):
        sheet = sheet_of(**{f"biz_share_{'x' * 60}": 0.5})
        (kpi,) = select_kpis_rules(sheet)
        assert len(kpi.label) <= 40

    def test_all_labels_within_schema_bound(self, fact_sheet):
        for kpi in select_kpis_rules(fact_sheet):
            assert len(kpi.label) <= 40
