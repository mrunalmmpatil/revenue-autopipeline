"""Business-report stage: a dedicated executive brief over the FactSheet.

The LLM chooses which KPIs to feature (by fact id — the report renders the
fact's pipeline-computed value, so numbers never come from the model) and
writes the headline, plain-English executive summary, findings, and
recommendations, all citing BUSINESS fact ids only. On any LLM failure a
deterministic template brief is assembled from the same business facts, so the
Business Insights tab always has stakeholder-appropriate content — even fully
offline. Technical facts (model metrics, correlations, data quality, raw
per-row stats) never reach this brief; they live on the Pipeline Report tab.
"""

from __future__ import annotations

import logging

from autopipeline.agent.client import LLMClient
from autopipeline.agent.planner import run_ladder
from autopipeline.agent.prompts import business_report_prompts
from autopipeline.config import LLMConfig
from autopipeline.reporting.labels import humanize_label
from autopipeline.reporting.themes import select_theme_rules
from autopipeline.schemas import (
    BusinessFinding,
    BusinessKPI,
    BusinessReport,
    FactSheet,
    PlanProvenance,
    business_facts,
    validate_business_report,
)

logger = logging.getLogger(__name__)

MAX_RULE_KPIS = 5

_CORE_KPIS = (
    ("biz_total_revenue", "Total revenue"),
    ("biz_transactions", "Transactions"),
    ("biz_avg_transaction", "Avg transaction"),
)


def generate_business_report(
    fact_sheet: FactSheet,
    llm: LLMConfig,
    business_context: str | None = None,
    target_column: str = "",
    client: LLMClient | None = None,
) -> tuple[BusinessReport | None, PlanProvenance]:
    """LLM executive brief; on failure, a deterministic template brief so the
    Business tab works offline. Only the degenerate empty-business frame yields
    ``(None, provenance)``."""
    report, provenance = run_ladder(
        BusinessReport,
        business_report_prompts(
            fact_sheet, business_context=business_context, target_column=target_column
        ),
        lambda r: validate_business_report(r, fact_sheet),
        llm,
        client=client,
    )
    if report is None:
        report = template_business_report(fact_sheet, business_context, target_column)
        logger.info(
            "Business report via template fallback (%s)%s",
            provenance.fallback_reason,
            "" if report is not None else "; no business facts, tab shows KPIs only",
        )
    return report, provenance


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _fmt(value: float | str | None) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "—"
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= threshold:
            return f"{value / threshold:,.1f}{suffix}"
    return f"{value:,.2f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def template_business_report(
    fact_sheet: FactSheet,
    business_context: str | None = None,
    target_column: str = "",
) -> BusinessReport | None:
    """Deterministic offline business brief built from business facts only.
    Returns ``None`` only for the degenerate frame where the three core
    business facts are absent (then the tab shows KPIs + charts alone)."""
    facts = {f.id: f for f in business_facts(fact_sheet).facts if f.value is not None}
    if sum(fid in facts for fid, _ in _CORE_KPIS) < 3:
        return None

    metric = humanize_label(target_column) if target_column else "revenue"
    total, n_tx, avg = facts["biz_total_revenue"], facts["biz_transactions"], facts["biz_avg_transaction"]
    share_ids = sorted(k for k in facts if k.startswith("biz_share_"))

    # Opener: what the data is about (+ the client's business when context names one).
    opener: list[str] = []
    if business_context:
        opener.append(business_context.strip())
    opener.append(
        f"This brief covers {n_tx.value:,.0f} records with a combined {metric} of "
        f"{_fmt(total.value)} (about {_fmt(avg.value)} each)."
    )
    if share_ids:
        dim = share_ids[0][len("biz_share_") :]
        opener.append(
            f"Results vary across {humanize_label(dim)} segments, with a clear leader "
            f"carrying {_pct(facts[share_ids[0]].value)} of the total."
        )
    if "biz_best_month" in facts:
        tail = (
            f" and softest in {facts['biz_worst_month'].value}"
            if "biz_worst_month" in facts
            else ""
        )
        opener.append(f"Activity peaked in {facts['biz_best_month'].value}{tail}.")
    executive_summary = _clip(" ".join(opener), 1500)

    findings: list[BusinessFinding] = [
        BusinessFinding(
            title="Overall performance",
            body=(
                f"Total {metric} reached {_fmt(total.value)} across {n_tx.value:,.0f} "
                f"records, averaging {_fmt(avg.value)} per record."
            ),
            supporting_fact_ids=["biz_total_revenue", "biz_transactions", "biz_avg_transaction"],
        )
    ]
    if share_ids:
        dim = share_ids[0][len("biz_share_") :]
        findings.append(
            BusinessFinding(
                title="Concentration by segment",
                body=(
                    f"The leading {humanize_label(dim)} segment accounts for "
                    f"{_pct(facts[share_ids[0]].value)} of the total — worth watching "
                    "and building on."
                ),
                supporting_fact_ids=[share_ids[0]],
            )
        )
    if "biz_mom_growth" in facts:
        findings.append(
            BusinessFinding(
                title="Recent momentum",
                body=(
                    f"The most recent month moved {_pct(facts['biz_mom_growth'].value)} "
                    "versus the month before — confirm the trend before acting on it."
                ),
                supporting_fact_ids=["biz_mom_growth"],
            )
        )
    elif "biz_best_month" in facts:
        findings.append(
            BusinessFinding(
                title="Seasonal pattern",
                body=(
                    f"{metric.capitalize()} was strongest in {facts['biz_best_month'].value}"
                    + (
                        f" and weakest in {facts['biz_worst_month'].value}"
                        if "biz_worst_month" in facts
                        else ""
                    )
                    + " — a rhythm to plan promotions and staffing around."
                ),
                supporting_fact_ids=[
                    fid for fid in ("biz_best_month", "biz_worst_month") if fid in facts
                ],
            )
        )

    # Ensure at least 3 findings by padding from any remaining business facts.
    used = {fid for f in findings for fid in f.supporting_fact_ids}
    for fid, fact in facts.items():
        if len(findings) >= 3:
            break
        if fid in used:
            continue
        findings.append(
            BusinessFinding(title="Additional insight", body=fact.statement, supporting_fact_ids=[fid])
        )

    recommendations = [
        "Double down on the strongest segments and shore up the weakest.",
        "Time promotions and staffing around the busiest and slowest periods.",
        "Track the average value per record month over month to catch shifts early.",
    ]

    report = BusinessReport(
        headline=_clip(f"{metric.capitalize()} performance overview — {_fmt(total.value)} total", 200),
        theme=select_theme_rules(business_context),
        executive_summary=executive_summary,
        kpis=select_kpis_rules(fact_sheet),
        findings=findings[:5],
        recommendations=recommendations,
    )
    errors = validate_business_report(report, fact_sheet)
    assert not errors, f"template_business_report produced an invalid report: {errors}"
    return report


def _clip_label(label: str) -> str:
    return label if len(label) <= 40 else label[:37] + "..."


def select_kpis_rules(fact_sheet: FactSheet) -> list[BusinessKPI]:
    """Adaptive rule-based KPI tiles for when there is no LLM report: the core
    money KPIs first, then whatever business signals this dataset supports (time
    trend if a date column existed, segment concentration if a categorical did).
    Only ever surfaces BUSINESS facts. May return fewer than 3 on legacy sheets."""
    known = fact_sheet.ids()
    kpis = [
        BusinessKPI(fact_id=fact_id, label=label)
        for fact_id, label in _CORE_KPIS
        if fact_id in known
    ]

    extras: list[BusinessKPI] = []
    if "biz_mom_growth" in known:
        extras.append(BusinessKPI(fact_id="biz_mom_growth", label="MoM growth"))
    share_ids = sorted(fid for fid in known if fid.startswith("biz_share_"))
    if share_ids:
        dim = share_ids[0][len("biz_share_") :]
        extras.append(
            BusinessKPI(fact_id=share_ids[0], label=_clip_label(f"Top {dim} share"))
        )

    return (kpis + extras)[:MAX_RULE_KPIS]
