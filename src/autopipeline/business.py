"""Business-report stage: a dedicated LLM executive brief over the FactSheet.

The LLM chooses which KPIs to feature (by fact id — the report renders the
fact's pipeline-computed value, so numbers never come from the model) and
writes headline, findings, and recommendations, all citing fact ids.

Unlike insights there is no template fallback here: when the ladder fails the
report is simply absent, and the business tab of the HTML report falls back to
the regular insights with KPI tiles chosen by ``select_kpis_rules``.
"""

from __future__ import annotations

import logging

from autopipeline.agent.client import LLMClient
from autopipeline.agent.planner import run_ladder
from autopipeline.agent.prompts import business_report_prompts
from autopipeline.config import LLMConfig
from autopipeline.schemas import (
    BusinessKPI,
    BusinessReport,
    FactSheet,
    PlanProvenance,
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
    client: LLMClient | None = None,
) -> tuple[BusinessReport | None, PlanProvenance]:
    """LLM executive brief, or ``(None, provenance)`` when the ladder fails."""
    report, provenance = run_ladder(
        BusinessReport,
        business_report_prompts(fact_sheet, business_context=business_context),
        lambda r: validate_business_report(r, fact_sheet),
        llm,
        client=client,
    )
    if report is None:
        logger.info(
            "No business report (%s); the report page falls back to insights + rule KPIs",
            provenance.fallback_reason,
        )
    return report, provenance


def _clip_label(label: str) -> str:
    return label if len(label) <= 40 else label[:37] + "..."


def select_kpis_rules(fact_sheet: FactSheet) -> list[BusinessKPI]:
    """Adaptive rule-based KPI tiles for when there is no LLM report: the core
    money KPIs first, then whatever this dataset supports (time trend if a date
    column existed, segment concentration if a categorical did, model quality
    otherwise). May return fewer than 3 tiles on legacy fact sheets."""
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
    if not extras and "model_best" in known:
        extras.append(BusinessKPI(fact_id="model_best", label="Best model"))

    return (kpis + extras)[:MAX_RULE_KPIS]
