"""Insights: FactSheet -> InsightsReport.

The LLM path reuses the planner ladder — parse, Pydantic, then
``validate_insights`` which rejects any citation of a fact id that is not in
the FactSheet (the anti-hallucination gate). On any failure the template
fallback assembles a grounded report from the facts themselves, so the report
always exists and every number in it was computed by the pipeline.
"""

from __future__ import annotations

import logging

from autopipeline.agent.client import LLMClient
from autopipeline.agent.planner import run_ladder
from autopipeline.agent.prompts import insights_prompts
from autopipeline.config import LLMConfig
from autopipeline.schemas import (
    Fact,
    FactSheet,
    Insight,
    InsightsReport,
    PlanProvenance,
    validate_insights,
)

logger = logging.getLogger(__name__)

MAX_TEMPLATE_INSIGHTS = 8


def _facts_of_kind(sheet: FactSheet, kind: str) -> list[Fact]:
    return [f for f in sheet.facts if f.kind == kind]


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def template_insights(fact_sheet: FactSheet) -> InsightsReport:
    """Deterministic f-string narrative: at least 3 insights, every finding
    cites the facts it is built from."""
    target = _facts_of_kind(fact_sheet, "target")
    correlations = _facts_of_kind(fact_sheet, "correlation")
    groups = _facts_of_kind(fact_sheet, "group_revenue")
    quality = _facts_of_kind(fact_sheet, "data_quality")
    model = _facts_of_kind(fact_sheet, "model")
    importances = _facts_of_kind(fact_sheet, "importance")

    insights: list[Insight] = []

    if target:
        insights.append(
            Insight(
                title="Revenue at a glance",
                body=_clip(" ".join(f.statement for f in target[:3]), 800),
                kind="finding",
                supporting_fact_ids=[f.id for f in target[:3]],
            )
        )
    if correlations:
        top = correlations[:3]
        insights.append(
            Insight(
                title="Strongest revenue drivers",
                body=_clip(
                    "The features most correlated with the target: "
                    + " ".join(f.statement for f in top),
                    800,
                ),
                kind="finding",
                supporting_fact_ids=[f.id for f in top],
            )
        )
    if groups:
        top_groups = groups[:4]
        insights.append(
            Insight(
                title="Segment performance",
                body=_clip(" ".join(f.statement for f in top_groups), 800),
                kind="finding",
                supporting_fact_ids=[f.id for f in top_groups],
            )
        )
    if model:
        cited = model + importances[:2]
        insights.append(
            Insight(
                title="Model performance",
                body=_clip(" ".join(f.statement for f in cited), 800),
                kind="finding",
                supporting_fact_ids=[f.id for f in cited],
            )
        )
    if quality:
        cited_quality = quality[:4]
        insights.append(
            Insight(
                title="Data quality caveats",
                body=_clip(" ".join(f.statement for f in cited_quality), 800),
                kind="caveat",
                supporting_fact_ids=[f.id for f in cited_quality],
            )
        )

    generic: list[Insight] = [
        Insight(
            title="Validate findings with domain experts",
            body=(
                "These results are generated automatically from historical data. "
                "Review the cleaning log and confirm segment-level differences with "
                "business stakeholders before acting on them."
            ),
            kind="recommendation",
        ),
        Insight(
            title="Replay this run for auditability",
            body=(
                "The cleaning and modeling plans for this run are saved as JSON and "
                "can be replayed to reproduce every number in this report exactly."
            ),
            kind="recommendation",
        ),
        Insight(
            title="Monitor data freshness",
            body=(
                "Re-run the pipeline as new voyages close so insights track current "
                "performance rather than historical averages."
            ),
            kind="recommendation",
        ),
    ]
    for extra in generic:
        if len(insights) >= 3:
            break
        insights.append(extra)
    insights = insights[:MAX_TEMPLATE_INSIGHTS]

    summary_parts = [f.statement for f in (target[:1] + groups[:2] + model[:1])]
    executive_summary = _clip(
        " ".join(summary_parts)
        or "Automated analysis completed; see the insights below.",
        1500,
    )

    report = InsightsReport(
        executive_summary=executive_summary,
        insights=insights,
        data_quality_notes=[_clip(f.statement, 300) for f in quality[:6]],
        model_summary=_clip(model[0].statement, 800) if model else "",
    )
    errors = validate_insights(report, fact_sheet)
    if errors:  # defensive: the template must never emit invalid citations
        raise RuntimeError(f"Template insights failed validation: {errors}")
    return report


def generate_insights(
    fact_sheet: FactSheet,
    llm: LLMConfig,
    business_context: str | None = None,
    client: LLMClient | None = None,
) -> tuple[InsightsReport, PlanProvenance]:
    report, provenance = run_ladder(
        InsightsReport,
        insights_prompts(fact_sheet, business_context=business_context),
        lambda r: validate_insights(r, fact_sheet),
        llm,
        client=client,
    )
    if report is None:
        logger.info("Using template insights (%s)", provenance.fallback_reason)
        report = template_insights(fact_sheet)
    return report, provenance
