"""Prompt builders: every prompt embeds the exact JSON schema of the plan it
requests, plus only aggregate data (the DataProfile or FactSheet — never raw
rows; sample values are included only when llm.send_sample_rows opts in, and
they are already truncated to 5 per column in the profile).

Each builder returns ``(system, user)`` message strings.
"""

from __future__ import annotations

import json

from autopipeline.reporting.labels import humanize_label
from autopipeline.schemas import (
    BusinessReport,
    CleaningPlan,
    DataProfile,
    FactSheet,
    InsightsReport,
    ModelingPlan,
    business_facts,
)

JSON_ONLY_RULES = (
    "Respond with a single JSON object and nothing else — no prose, no markdown "
    "fences, no comments. Every field must conform to the JSON schema provided. "
    "Use only column names that appear in the data profile."
)


def _schema_block(model: type) -> str:
    return json.dumps(model.model_json_schema(), indent=1)


def _profile_block(profile: DataProfile, send_samples: bool) -> str:
    exclude = None if send_samples else {"columns": {"__all__": {"sample_values"}}}
    return profile.model_dump_json(indent=1, exclude=exclude)


def _context_block(business_context: str | None) -> str:
    if not business_context:
        return ""
    return f"\nBusiness context provided by the user:\n{business_context}\n"


def cleaning_plan_prompts(
    profile: DataProfile,
    business_context: str | None = None,
    user_target: str | None = None,
    send_samples: bool = False,
) -> tuple[str, str]:
    system = (
        "You are a senior data engineer designing a cleaning plan for a tabular "
        "revenue dataset. You decide per-column roles, imputation, encoding and "
        "outlier handling; a deterministic executor applies your plan through a "
        "whitelisted operation registry. You cannot write code — only choose "
        "from the enums in the schema.\n\n"
        f"JSON schema of the required CleaningPlan:\n{_schema_block(CleaningPlan)}\n\n"
        + JSON_ONLY_RULES
    )
    target_hint = (
        f"The user requires target_column='{user_target}'.\n"
        if user_target
        else "Choose the most plausible numeric revenue-like target column.\n"
    )
    user = (
        "Design a CleaningPlan for this dataset profile.\n"
        + target_hint
        + _context_block(business_context)
        + f"\nData profile (aggregates only):\n{_profile_block(profile, send_samples)}"
    )
    return system, user


def modeling_plan_prompts(
    profile: DataProfile,
    business_context: str | None = None,
    send_samples: bool = False,
) -> tuple[str, str]:
    system = (
        "You are a senior ML engineer configuring a regression model comparison. "
        "You choose candidate models, cross-validation settings and feature "
        "selection; a deterministic trainer executes the plan with leakage-safe "
        "sklearn pipelines. You cannot write code — only choose from the enums "
        "and bounded numbers in the schema.\n\n"
        f"JSON schema of the required ModelingPlan:\n{_schema_block(ModelingPlan)}\n\n"
        + JSON_ONLY_RULES
    )
    user = (
        "Design a ModelingPlan for this dataset profile.\n"
        + _context_block(business_context)
        + f"\nData profile (aggregates only):\n{_profile_block(profile, send_samples)}"
    )
    return system, user


def insights_prompts(
    fact_sheet: FactSheet,
    business_context: str | None = None,
) -> tuple[str, str]:
    system = (
        "You are a business analyst writing an executive narrative over "
        "pre-computed facts. Every number you mention must come verbatim from "
        "the fact sheet, and every insight must cite the ids of the facts that "
        "support it in supporting_fact_ids. Do not invent, recompute, or "
        "extrapolate numbers. Citing an id that is not in the fact sheet is an "
        "automatic rejection.\n\n"
        f"JSON schema of the required InsightsReport:\n{_schema_block(InsightsReport)}\n\n"
        + JSON_ONLY_RULES
    )
    user = (
        "Write an InsightsReport grounded in these facts.\n"
        + _context_block(business_context)
        + f"\nFact sheet:\n{fact_sheet.model_dump_json(indent=1)}"
    )
    return system, user


def business_report_prompts(
    fact_sheet: FactSheet,
    business_context: str | None = None,
    target_column: str = "",
) -> tuple[str, str]:
    system = (
        "You are a chief analytics officer writing an executive brief for a "
        "NON-TECHNICAL business audience — the CEO, sales, leadership, and "
        "clients. Write like a management consultant briefing the board: "
        "confident, plain business English, focused on money, customers, and "
        "decisions. Produce: a headline, a short executive_summary, 3-6 KPIs, "
        "findings, and actionable recommendations.\n\n"
        "FIRST, WORK OUT WHAT BUSINESS THIS IS. From the revenue metric, the "
        "segments, the seasons, and any business context, infer WHAT THIS DATA "
        "IS ABOUT — what kind of company or operation it most likely is (for "
        "example an online retailer, a used-car marketplace, a property market, "
        "a hospitality or spa business, a grocery chain), what it actually sells, "
        "and who its customers are. Open executive_summary with 1-2 sentences "
        "that name this business in plain words and say what its sales represent, "
        "so a reader with zero prior context instantly understands the subject; "
        "then give the scope, time range, and the segments that matter. If the "
        "business context names a specific client or company, frame that client's "
        "business by name. State your read of the business with confidence — "
        "describe the company and its sales directly, not 'the dataset' or 'the "
        "records'; the words 'data', 'dataset', 'rows', and 'records' should not "
        "appear in the brief.\n\n"
        "AUDIENCE RULES — do NOT use or mention any of: statistical terms (mean, "
        "median, standard deviation, correlation, Pearson, skew, skewness, "
        "outliers, distribution, percentile); model or machine-learning terms "
        "(model, R², RMSE, accuracy, XGBoost, random forest, feature "
        "importance); or data-cleaning, row-count, or raw column-name jargon. "
        "Translate segment and dimension names into readable words. Talk about "
        "revenue, sales, customers, products, segments, seasons, and what to do "
        "about them. ('Average' and 'total' are fine.)\n\n"
        "Choose 3-6 KPIs by fact_id from the fact sheet — the ones most relevant "
        "to THIS business; you supply only the label, and the report renders the "
        "fact's actual value. Keep every KPI label SHORT AND CLEAR — at most 3 "
        "words / ~18 characters so it fits on a dashboard tile (e.g. 'Total "
        "revenue', 'Avg. order', 'Top region', 'Monthly growth'). Also choose the "
        "report theme that suits the "
        "company: 'classic' (blue, the default), 'forest' (green — grocery, "
        "agriculture, health, sustainability), or 'ember' (warm orange — retail, "
        "hospitality, food & beverage, consumer brands).\n\n"
        "Every number you mention must come verbatim from the fact sheet, and "
        "every finding must cite the ids of the facts that support it in "
        "supporting_fact_ids. Do not invent, recompute, or extrapolate numbers. "
        "Citing an id that is not in the fact sheet is an automatic rejection.\n\n"
        f"JSON schema of the required BusinessReport:\n{_schema_block(BusinessReport)}\n\n"
        + JSON_ONLY_RULES
    )
    metric_line = (
        f"\nThe revenue figures below summarise '{humanize_label(target_column)}' "
        "(the sales measure for this business) — describe it in plain words.\n"
        if target_column
        else ""
    )
    user = (
        "Write a BusinessReport grounded in these business facts.\n"
        + _context_block(business_context)
        + metric_line
        + f"\nFact sheet:\n{business_facts(fact_sheet).model_dump_json(indent=1)}"
    )
    return system, user


def corrective_user_message(original_user: str, raw_response: str, errors: list[str]) -> str:
    """One corrective retry: original request + what came back + why it failed."""
    error_lines = "\n".join(f"- {e}" for e in errors)
    return (
        f"{original_user}\n\n"
        f"Your previous response was rejected for these reasons:\n{error_lines}\n\n"
        f"Previous response:\n{raw_response}\n\n"
        "Return a corrected JSON object that fixes every error. "
        "Respond with JSON only."
    )
