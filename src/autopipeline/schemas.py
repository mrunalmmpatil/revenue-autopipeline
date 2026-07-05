"""All cross-stage Pydantic contracts and their semantic validators.

The LLM planner and the rule-based fallback both emit these exact types.
Every LLM decision is an enum member or a bounded number — nothing here
accepts code, expressions, or arbitrary operations.

Semantic validators return a list of error strings (empty = valid) so the
planner can feed failures back to the LLM as a corrective-retry message.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

MAX_SAMPLE_VALUES = 5
SAMPLE_VALUE_MAX_LEN = 40
MAX_DROP_FRACTION = 0.6

# ---------------------------------------------------------------------------
# Data profile (pipeline -> planner)
# ---------------------------------------------------------------------------


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_fraction: float = Field(ge=0.0, le=1.0)
    n_unique: int = Field(ge=0)
    sample_values: list[str] = []
    is_numeric: bool = False
    looks_like_date: bool = False
    # numeric-only summary stats
    min: float | None = None
    max: float | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    skewness: float | None = None


class DataProfile(BaseModel):
    n_rows: int = Field(ge=0)
    n_columns: int = Field(ge=0)
    n_duplicate_rows: int = Field(ge=0)
    columns: list[ColumnProfile]

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


# ---------------------------------------------------------------------------
# Cleaning plan (planner -> cleaning executor)
# ---------------------------------------------------------------------------


class ColumnRole(str, Enum):
    target = "target"
    feature = "feature"
    identifier = "identifier"
    datetime = "datetime"
    drop = "drop"


class ImputationStrategy(str, Enum):
    median = "median"
    mean = "mean"
    mode = "mode"
    constant_zero = "constant_zero"
    constant_missing = "constant_missing"
    drop_rows = "drop_rows"
    none = "none"


class EncodingStrategy(str, Enum):
    onehot = "onehot"
    ordinal = "ordinal"
    frequency = "frequency"
    target = "target"
    none = "none"


class OutlierMethod(str, Enum):
    iqr = "iqr"
    zscore = "zscore"
    none = "none"


class OutlierAction(str, Enum):
    remove = "remove"
    clip = "clip"
    none = "none"


class OutlierSpec(BaseModel):
    method: OutlierMethod = OutlierMethod.none
    action: OutlierAction = OutlierAction.none
    iqr_multiplier: float = Field(1.5, ge=1.0, le=3.0)
    zscore_threshold: float = Field(3.0, ge=2.0, le=5.0)


class ColumnCleaningSpec(BaseModel):
    column: str
    role: ColumnRole
    imputation: ImputationStrategy = ImputationStrategy.none
    encoding: EncodingStrategy = EncodingStrategy.none
    outlier: OutlierSpec = OutlierSpec()
    parse_as_date: bool = False
    reason: str = Field("", max_length=300)


class CleaningPlan(BaseModel):
    target_column: str
    columns: list[ColumnCleaningSpec]
    drop_duplicate_rows: bool = True
    rationale: str = Field("", max_length=1000)

    def spec(self, name: str) -> ColumnCleaningSpec | None:
        return next((s for s in self.columns if s.column == name), None)

    def feature_columns(self) -> list[str]:
        return [s.column for s in self.columns if s.role == ColumnRole.feature]


# ---------------------------------------------------------------------------
# Modeling plan (planner -> trainer)
# ---------------------------------------------------------------------------


class ModelName(str, Enum):
    linear_regression = "linear_regression"
    ridge = "ridge"
    random_forest = "random_forest"
    xgboost = "xgboost"


class FeatureSelection(str, Enum):
    none = "none"
    top_k_correlation = "top_k_correlation"
    model_importance = "model_importance"


class ModelingPlan(BaseModel):
    candidate_models: list[ModelName] = Field(min_length=2)
    cv_folds: int = Field(5, ge=3, le=10)
    test_size: float = Field(0.2, ge=0.1, le=0.3)
    primary_metric: Literal["r2", "rmse"] = "r2"
    feature_selection: FeatureSelection = FeatureSelection.none
    top_k_features: int = Field(20, ge=5, le=60)
    hyperparameter_preset: Literal["default", "light_tuning"] = "default"
    rationale: str = Field("", max_length=1000)


# ---------------------------------------------------------------------------
# EDA + FactSheet (pipeline -> insights LLM; the grounding contract)
# ---------------------------------------------------------------------------


class TopSegmentShare(BaseModel):
    level: str
    share: float = Field(ge=0.0, le=1.0)  # fraction of total revenue


class BusinessMetrics(BaseModel):
    """Deterministic business KPIs computed by pandas over the cleaned data."""

    total_revenue: float
    n_transactions: int = Field(ge=0)
    avg_transaction: float
    revenue_share: dict[str, TopSegmentShare] = {}  # dim -> top segment by revenue sum
    monthly_revenue: dict[str, float] = {}  # "YYYY-MM" -> revenue sum, chronological
    mom_growth: float | None = None  # latest vs previous month, as a fraction
    best_month: str | None = None
    worst_month: str | None = None


class EDAResult(BaseModel):
    summary_stats: dict[str, dict[str, float]] = {}
    correlations_with_target: dict[str, float] = {}
    correlation_matrix: dict[str, dict[str, float]] = {}
    group_revenue: dict[str, dict[str, float]] = {}  # categorical dim -> level -> mean target
    business: BusinessMetrics | None = None


class Fact(BaseModel):
    id: str
    kind: Literal[
        "target", "correlation", "group_revenue", "data_quality", "model", "importance", "business"
    ]
    statement: str
    value: float | str | None = None


class FactSheet(BaseModel):
    facts: list[Fact] = []

    def ids(self) -> set[str]:
        return {f.id for f in self.facts}

    def add(self, fact: Fact) -> None:
        self.facts.append(fact)


# Fact kinds safe to show a non-technical business audience. Everything else
# (raw target stats, correlations, data-quality, model metrics, importances) is
# technical and belongs on the Pipeline Report tab only.
BUSINESS_FACT_KINDS = frozenset({"business", "group_revenue"})


def business_facts(sheet: FactSheet) -> FactSheet:
    """A FactSheet filtered to business-audience facts (see BUSINESS_FACT_KINDS)."""
    return FactSheet(facts=[f for f in sheet.facts if f.kind in BUSINESS_FACT_KINDS])


# ---------------------------------------------------------------------------
# Model results (trainer -> report)
# ---------------------------------------------------------------------------


class ModelScore(BaseModel):
    model: ModelName
    cv_metrics: dict[str, float]  # r2_mean, r2_std, rmse_mean, rmse_std, mae_mean, mse_mean
    fit_seconds: float | None = None


class ModelResults(BaseModel):
    scores: list[ModelScore]
    best_model: ModelName
    holdout_metrics: dict[str, float]  # r2, rmse, mse, mae
    feature_importances: dict[str, float] = {}
    n_features_used: int = 0
    test_size: float
    cv_folds: int


# ---------------------------------------------------------------------------
# Insights (planner -> report; grounded in FactSheet)
# ---------------------------------------------------------------------------


class Insight(BaseModel):
    title: str = Field(max_length=120)
    body: str = Field(max_length=800)
    kind: Literal["finding", "caveat", "recommendation"]
    supporting_fact_ids: list[str] = []


class InsightsReport(BaseModel):
    executive_summary: str = Field(max_length=1500)
    insights: list[Insight] = Field(min_length=3, max_length=8)
    data_quality_notes: list[str] = Field(default=[], max_length=6)
    model_summary: str = Field("", max_length=800)


# ---------------------------------------------------------------------------
# Business report (planner -> report; the executive-brief tab)
# ---------------------------------------------------------------------------

# Kept in sync with reporting/themes.py THEMES (test-enforced). The LLM picks a
# THEME NAME, never raw colors — every theme's palette is pre-validated.
ReportTheme = Literal["classic", "forest", "ember"]


class BusinessKPI(BaseModel):
    """A KPI tile: the LLM picks the fact and labels it; the report renders
    the fact's pipeline-computed value. Numbers never come from the model."""

    fact_id: str
    label: str = Field(max_length=40)


class BusinessFinding(BaseModel):
    title: str = Field(max_length=120)
    body: str = Field(max_length=800)
    supporting_fact_ids: list[str] = Field(min_length=1)


class BusinessReport(BaseModel):
    headline: str = Field(max_length=200)
    theme: ReportTheme = "classic"  # visual theme suited to the company/dataset
    # Plain-English opener for the Business Insights tab (audience: non-technical
    # stakeholders). Default "" keeps older saved business_report.json loadable.
    executive_summary: str = Field("", max_length=1500)
    kpis: list[BusinessKPI] = Field(min_length=3, max_length=6)
    findings: list[BusinessFinding] = Field(min_length=3, max_length=5)
    recommendations: list[Annotated[str, StringConstraints(min_length=1, max_length=300)]] = (
        Field(min_length=3, max_length=5)
    )


# ---------------------------------------------------------------------------
# Provenance + cleaning log (audit trail)
# ---------------------------------------------------------------------------

FallbackReason = Literal[
    "no_api_key",
    "llm_disabled",
    "timeout",
    "invalid_json",
    "validation_failed",
    "semantic_check_failed",
]


class PlanProvenance(BaseModel):
    source: Literal["llm", "fallback", "replay"]
    llm_model_id: str | None = None
    attempts: int = 0
    fallback_reason: FallbackReason | None = None
    raw_response: str | None = None


class CleaningAction(BaseModel):
    step: str
    column: str | None = None
    detail: str
    rows_affected: int = 0


class CleaningLog(BaseModel):
    rows_before: int
    rows_after: int = 0
    actions: list[CleaningAction] = []

    def add(self, step: str, detail: str, column: str | None = None, rows_affected: int = 0) -> None:
        self.actions.append(
            CleaningAction(step=step, column=column, detail=detail, rows_affected=rows_affected)
        )


# ---------------------------------------------------------------------------
# Semantic validators — "valid JSON, insane plan" catchers
# ---------------------------------------------------------------------------


def validate_cleaning_plan(plan: CleaningPlan, profile: DataProfile) -> list[str]:
    errors: list[str] = []
    profile_names = set(profile.column_names())

    seen: set[str] = set()
    for spec in plan.columns:
        if spec.column not in profile_names:
            errors.append(f"Column '{spec.column}' does not exist in the dataset.")
        if spec.column in seen:
            errors.append(f"Column '{spec.column}' appears more than once in the plan.")
        seen.add(spec.column)

    targets = [s for s in plan.columns if s.role == ColumnRole.target]
    if len(targets) != 1:
        errors.append(f"Exactly one column must have role='target' (found {len(targets)}).")
    else:
        tspec = targets[0]
        if tspec.column != plan.target_column:
            errors.append(
                f"target_column '{plan.target_column}' does not match the column with "
                f"role='target' ('{tspec.column}')."
            )
        if tspec.encoding != EncodingStrategy.none:
            errors.append("The target column must not be encoded (encoding must be 'none').")
        tprofile = profile.column(tspec.column)
        if tprofile is not None:
            if not tprofile.is_numeric:
                errors.append(f"Target column '{tspec.column}' must be numeric.")
            if tprofile.null_fraction >= 0.05:
                errors.append(
                    f"Target column '{tspec.column}' has {tprofile.null_fraction:.0%} nulls "
                    "(must be < 5%)."
                )

    n_dropped = sum(1 for s in plan.columns if s.role in (ColumnRole.drop, ColumnRole.identifier))
    if profile.n_columns > 0 and n_dropped / profile.n_columns > MAX_DROP_FRACTION:
        errors.append(
            f"Plan drops {n_dropped}/{profile.n_columns} columns "
            f"(more than {MAX_DROP_FRACTION:.0%} of the dataset)."
        )

    for spec in plan.columns:
        cprofile = profile.column(spec.column)
        if cprofile is None:
            continue
        if spec.parse_as_date and cprofile.is_numeric:
            errors.append(f"parse_as_date is only valid for string columns ('{spec.column}').")

    return errors


def validate_modeling_plan(plan: ModelingPlan, profile: DataProfile) -> list[str]:
    errors: list[str] = []
    if len(set(plan.candidate_models)) < 2:
        errors.append("candidate_models must contain at least 2 distinct models.")
    if plan.feature_selection != FeatureSelection.none and plan.top_k_features > max(
        profile.n_columns, 5
    ):
        errors.append(
            f"top_k_features={plan.top_k_features} exceeds the number of columns "
            f"({profile.n_columns})."
        )
    return errors


def validate_insights(report: InsightsReport, fact_sheet: FactSheet) -> list[str]:
    errors: list[str] = []
    known = fact_sheet.ids()
    for i, insight in enumerate(report.insights):
        unknown = [fid for fid in insight.supporting_fact_ids if fid not in known]
        if unknown:
            errors.append(
                f"Insight {i + 1} ('{insight.title}') cites unknown fact ids: {unknown}."
            )
        if insight.kind == "finding" and not insight.supporting_fact_ids:
            errors.append(
                f"Insight {i + 1} ('{insight.title}') is a finding but cites no facts."
            )
    return errors


def validate_business_report(report: BusinessReport, fact_sheet: FactSheet) -> list[str]:
    errors: list[str] = []
    known = {f.id: f for f in fact_sheet.facts}

    seen: set[str] = set()
    for kpi in report.kpis:
        if kpi.fact_id not in known:
            errors.append(f"KPI '{kpi.label}' cites unknown fact id: '{kpi.fact_id}'.")
        elif known[kpi.fact_id].value is None:
            errors.append(
                f"KPI '{kpi.label}' cites fact '{kpi.fact_id}' which has no value to display."
            )
        elif known[kpi.fact_id].kind not in BUSINESS_FACT_KINDS:
            errors.append(
                f"KPI '{kpi.label}' cites non-business fact '{kpi.fact_id}' "
                f"(kind={known[kpi.fact_id].kind}); the business brief may only cite "
                "business facts."
            )
        if kpi.fact_id in seen:
            errors.append(f"Fact id '{kpi.fact_id}' is used by more than one KPI.")
        seen.add(kpi.fact_id)

    for i, finding in enumerate(report.findings):
        unknown = [fid for fid in finding.supporting_fact_ids if fid not in known]
        if unknown:
            errors.append(
                f"Finding {i + 1} ('{finding.title}') cites unknown fact ids: {unknown}."
            )
        technical = [
            fid
            for fid in finding.supporting_fact_ids
            if fid in known and known[fid].kind not in BUSINESS_FACT_KINDS
        ]
        if technical:
            errors.append(
                f"Finding {i + 1} ('{finding.title}') cites non-business facts: {technical}."
            )
    return errors
