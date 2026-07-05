"""Stage orchestration.

Every stage is a function ``stage(ctx) -> ctx`` over the PipelineContext, so
the CLI, notebooks, and the Streamlit app are all thin drivers over the same
code. ``run_pipeline`` chains them, times them, and persists the context
after every stage. Replay: pass saved plan JSON paths to skip the planner and
reproduce a run exactly (provenance source becomes "replay").
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

from sklearn.model_selection import train_test_split

from autopipeline.agent import planner
from autopipeline.business import generate_business_report
from autopipeline.cleaning.executor import apply_cleaning_plan
from autopipeline.config import AppConfig
from autopipeline.context import REPORT_HTML, PipelineContext
from autopipeline.eda import build_fact_sheet, run_eda
from autopipeline.ingestion import load_dataset
from autopipeline.insights import generate_insights
from autopipeline.modeling.trainer import build_model_facts, train_models
from autopipeline.profiling import build_profile
from autopipeline.reporting.html_report import write_report
from autopipeline.reporting.themes import select_theme_rules
from autopipeline.schemas import CleaningPlan, ModelingPlan, PlanProvenance

logger = logging.getLogger(__name__)


def stage_ingest(ctx: PipelineContext) -> PipelineContext:
    if ctx.dataset_path is None:
        raise ValueError("No dataset_path set on the context.")
    ctx.df = load_dataset(ctx.dataset_path)
    return ctx


def stage_profile(ctx: PipelineContext) -> PipelineContext:
    ctx.profile = build_profile(ctx.df)
    return ctx


def stage_plan_cleaning(
    ctx: PipelineContext, replay_path: Path | str | None = None
) -> PipelineContext:
    if replay_path is not None:
        ctx.cleaning_plan = CleaningPlan.model_validate_json(Path(replay_path).read_text())
        ctx.cleaning_provenance = PlanProvenance(source="replay")
        logger.info("Cleaning plan replayed from %s", replay_path)
        return ctx
    ctx.cleaning_plan, ctx.cleaning_provenance = planner.plan_cleaning(
        ctx.profile,
        ctx.config.llm,
        user_target=ctx.config.run.target_column,
        business_context=ctx.config.run.business_context,
    )
    return ctx


def stage_clean(ctx: PipelineContext) -> PipelineContext:
    ctx.clean_df, ctx.cleaning_log = apply_cleaning_plan(ctx.df, ctx.cleaning_plan)
    return ctx


def stage_eda(ctx: PipelineContext) -> PipelineContext:
    ctx.eda = run_eda(ctx.clean_df, ctx.cleaning_plan.target_column)
    ctx.fact_sheet = build_fact_sheet(
        ctx.eda, ctx.cleaning_plan.target_column, log=ctx.cleaning_log
    )
    return ctx


def stage_plan_modeling(
    ctx: PipelineContext, replay_path: Path | str | None = None
) -> PipelineContext:
    if replay_path is not None:
        ctx.modeling_plan = ModelingPlan.model_validate_json(Path(replay_path).read_text())
        ctx.modeling_provenance = PlanProvenance(source="replay")
        logger.info("Modeling plan replayed from %s", replay_path)
        return ctx
    ctx.modeling_plan, ctx.modeling_provenance = planner.plan_modeling(
        ctx.profile,
        ctx.config.llm,
        business_context=ctx.config.run.business_context,
    )
    return ctx


def stage_model(ctx: PipelineContext) -> PipelineContext:
    seed = ctx.config.run.seed
    ctx.model_results, ctx.best_pipeline = train_models(
        ctx.clean_df, ctx.cleaning_plan, ctx.modeling_plan, seed=seed
    )
    for fact in build_model_facts(ctx.model_results):
        ctx.fact_sheet.add(fact)

    # Recreate the deterministic holdout split for the predicted-vs-actual chart.
    target = ctx.cleaning_plan.target_column
    features = [c for c in ctx.clean_df.columns if c != target]
    _, X_test, _, y_test = train_test_split(
        ctx.clean_df[features],
        ctx.clean_df[target].astype(float),
        test_size=ctx.modeling_plan.test_size,
        random_state=seed,
    )
    ctx.predictions = (y_test.to_numpy(), ctx.best_pipeline.predict(X_test))
    return ctx


def stage_insights(ctx: PipelineContext) -> PipelineContext:
    ctx.insights, ctx.insights_provenance = generate_insights(
        ctx.fact_sheet,
        ctx.config.llm,
        business_context=ctx.config.run.business_context,
    )
    return ctx


def stage_business(ctx: PipelineContext) -> PipelineContext:
    """Dedicated LLM executive brief. No replay flag: unlike the cleaning and
    modeling plans this artifact changes no numbers, and a saved
    business_report.json replays implicitly via ``autopipeline report``
    (PipelineContext.load + stage_report render it verbatim). On failure
    business_report stays None and the report tab falls back to insights."""
    ctx.business_report, ctx.business_provenance = generate_business_report(
        ctx.fact_sheet,
        ctx.config.llm,
        business_context=ctx.config.run.business_context,
        target_column=ctx.cleaning_plan.target_column if ctx.cleaning_plan else "",
    )
    return ctx


def _resolve_theme(ctx: PipelineContext) -> tuple[str, str]:
    """Priority: --theme flag > the LLM's pick in the business report >
    keyword rules over the business context and column names > default."""
    if ctx.config.run.theme:
        return ctx.config.run.theme, "set by flag"
    if (
        ctx.business_report is not None
        and ctx.business_provenance is not None
        and ctx.business_provenance.source == "llm"
    ):
        return ctx.business_report.theme, "chosen by LLM"
    columns = tuple(ctx.clean_df.columns) if ctx.clean_df is not None else ()
    return select_theme_rules(ctx.config.run.business_context, columns), "keyword rules"


def stage_report(ctx: PipelineContext) -> PipelineContext:
    theme, theme_source = _resolve_theme(ctx)
    provenances = {
        name: prov
        for name, prov in (
            ("cleaning plan", ctx.cleaning_provenance),
            ("modeling plan", ctx.modeling_provenance),
            ("insights", ctx.insights_provenance),
            ("business report", ctx.business_provenance),
        )
        if prov is not None
    }
    ctx.report_path = write_report(
        ctx.run_dir / REPORT_HTML,
        run_id=ctx.run_id,
        target_column=ctx.cleaning_plan.target_column,
        profile=ctx.profile,
        cleaning_log=ctx.cleaning_log,
        eda=ctx.eda,
        insights=ctx.insights,
        provenances=provenances,
        results=ctx.model_results,
        clean_df=ctx.clean_df,
        predictions=ctx.predictions,
        generated_at=ctx.created_at,
        fact_sheet=ctx.fact_sheet,
        business_report=ctx.business_report,
        theme=theme,
        theme_source=theme_source,
    )
    return ctx


def run_pipeline(
    dataset_path: Path | str,
    config: AppConfig | None = None,
    run_id: str | None = None,
    cleaning_plan_path: Path | str | None = None,
    modeling_plan_path: Path | str | None = None,
    on_stage: Callable[[str, int, int], None] | None = None,
) -> PipelineContext:
    """Run every stage, persisting the context after each one.

    ``on_stage(name, index, total)`` is called just before each stage starts
    (and once with ``("done", total, total)`` at the end) so drivers like the
    Streamlit app can show progress. The CLI passes ``None`` — no behavior
    change.
    """
    ctx = PipelineContext.create(config=config, dataset_path=dataset_path, run_id=run_id)
    stages: list[tuple[str, callable]] = [
        ("ingest", stage_ingest),
        ("profile", stage_profile),
        ("plan_cleaning", lambda c: stage_plan_cleaning(c, cleaning_plan_path)),
        ("clean", stage_clean),
        ("eda", stage_eda),
        ("plan_modeling", lambda c: stage_plan_modeling(c, modeling_plan_path)),
        ("model", stage_model),
        ("insights", stage_insights),
        ("business", stage_business),
        ("report", stage_report),
    ]
    total = len(stages)
    for index, (name, stage) in enumerate(stages):
        if on_stage is not None:
            on_stage(name, index, total)
        started = time.perf_counter()
        ctx = stage(ctx)
        ctx.timings[name] = time.perf_counter() - started
        ctx.save()
        logger.info("Stage %-14s done in %.2fs", name, ctx.timings[name])
    if on_stage is not None:
        on_stage("done", total, total)
    logger.info("Run %s complete -> %s", ctx.run_id, ctx.report_path)
    return ctx
